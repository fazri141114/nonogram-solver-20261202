// Nonogram solver v2: exact line solving (forward/backward placement tables) with
// dirty-line propagation, probing (each unknown cell tried both ways; a value
// that contradicts is ruled out, cells both trials agree on are set), and
// depth-first search over the most constrained line's first unknown cell.
// Deterministic: no clock, no randomness, fixed branch order.
import * as fs from 'node:fs';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const U = 0, F = 1, E = 2;

let W = 0, H = 0;
let ROWS: number[][] = [], COLS: number[][] = [];
let work = 0;
let budget = 1e9;
let overBudget = false;

function parse(text: string) {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0].split(' ').map(Number);
  const clue = (l: string) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return { W: w, H: h, rows: lines.slice(1, 1 + h).map(clue), cols: lines.slice(1 + h, 1 + h + w).map(clue) };
}

// Solve one line in place against its clue. Returns 1 if a cell was set,
// 0 if nothing moved, -1 on contradiction.
function lineSolve(cells: Int8Array, clue: number[]): number {
  work++;
  if (work > budget) { overBudget = true; throw 0; }
  const L = cells.length, k = clue.length;
  const fPre = new Int32Array(L + 1), ePre = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    fPre[i + 1] = fPre[i] + (cells[i] === F ? 1 : 0);
    ePre[i + 1] = ePre[i] + (cells[i] === E ? 1 : 0);
  }
  const noF = (a: number, b: number) => fPre[b] - fPre[a] === 0;
  const noE = (a: number, b: number) => ePre[b] - ePre[a] === 0;
  const W1 = L + 1, W2 = L + 2;
  const fwd = new Uint8Array((k + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = noF(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && cells[i - 1] !== F;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && noE(s, i)) ok = j === 1 ? fwd[s] === 1 : s >= 1 && cells[s - 1] !== F && fwd[(j - 1) * W1 + s - 1] === 1;
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return -1;
  const bwd = new Uint8Array((k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noF(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = cells[i] !== F && bwd[j * W2 + i + 1] === 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && noE(i, e)) ok = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && cells[e] !== F && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }
  const fillMark = new Int32Array(L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noE(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && cells[s - 1] !== F && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && cells[e] !== F && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++; fillMark[e]--;
    }
  }
  let changed = 0, run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    if (cells[c] !== U) continue;
    let ce = false;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { ce = true; break; }
    }
    const cf = run > 0;
    if (!ce && !cf) return -1;
    if (cf && !ce) { cells[c] = F; changed = 1; }
    else if (ce && !cf) { cells[c] = E; changed = 1; }
  }
  return changed;
}

function sameClue(line: Int8Array, clue: number[]): boolean {
  let run = 0, k = 0;
  for (let i = 0; i < line.length; i++) {
    if (line[i] === F) run++;
    else if (run > 0) {
      if (k >= clue.length || clue[k] !== run) return false;
      k++; run = 0;
    }
  }
  if (run > 0) {
    if (k >= clue.length || clue[k] !== run) return false;
    k++;
  }
  return k === clue.length;
}

function verify(g: Int8Array): boolean {
  for (let y = 0; y < H; y++) if (!sameClue(g.subarray(y * W, (y + 1) * W), ROWS[y])) return false;
  const cb = new Int8Array(H);
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) cb[y] = g[y * W + x];
    if (!sameClue(cb, COLS[x])) return false;
  }
  return true;
}

// Line solving to a fixed point, dirty lines only. 1 solved, 0 stuck, -1 contradiction.
function propagate(g: Int8Array, rd: Uint8Array, cd: Uint8Array): number {
  const rb = new Int8Array(W), cb = new Int8Array(H);
  let more = true;
  while (more) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rd[y]) continue;
      rd[y] = 0;
      const line = g.subarray(y * W, (y + 1) * W);
      let unk = 0;
      for (let x = 0; x < W; x++) { rb[x] = line[x]; if (line[x] === U) unk++; }
      if (unk === 0) continue;
      const r = lineSolve(line, ROWS[y]);
      if (r < 0) return -1;
      if (r > 0) for (let x = 0; x < W; x++) if (line[x] !== rb[x]) { cd[x] = 1; more = true; }
    }
    for (let x = 0; x < W; x++) {
      if (!cd[x]) continue;
      cd[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) { cb[y] = g[y * W + x]; if (cb[y] === U) unk++; }
      if (unk === 0) continue;
      const r = lineSolve(cb, COLS[x]);
      if (r < 0) return -1;
      if (r > 0) for (let y = 0; y < H; y++) if (cb[y] !== g[y * W + x]) { g[y * W + x] = cb[y]; rd[y] = 1; more = true; }
    }
  }
  for (let i = 0; i < g.length; i++) if (g[i] === U) return 0;
  return verify(g) ? 1 : -1;
}

// Line solving with one cell set, on a copy, from that cell's row and column.
function trial(g: Int8Array, cell: number, value: number): { grid: Int8Array, status: number } {
  const h = g.slice();
  h[cell] = value;
  const rd = new Uint8Array(H), cd = new Uint8Array(W);
  rd[(cell / W) | 0] = 1;
  cd[cell % W] = 1;
  return { grid: h, status: propagate(h, rd, cd) };
}

// Probing: line solving, then each unknown cell tried both ways.
function probe(g: Int8Array): number {
  let st = propagate(g, new Uint8Array(H).fill(1), new Uint8Array(W).fill(1));
  if (st !== 0) return st;
  for (let moved = true; moved;) {
    moved = false;
    for (let cell = 0; cell < g.length; cell++) {
      if (g[cell] !== U) continue;
      const a = trial(g, cell, F);
      if (a.status === 1) { g.set(a.grid); return 1; }
      const b = trial(g, cell, E);
      if (b.status === 1 && a.status === -1) { g.set(b.grid); return 1; }
      if (a.status === -1 && b.status === -1) return -1;
      let changed = false;
      if (a.status === -1) { g.set(b.grid); changed = true; }
      else if (b.status === -1) { g.set(a.grid); changed = true; }
      else {
        for (let i = 0; i < g.length; i++) {
          if (g[i] === U && a.grid[i] !== U && a.grid[i] === b.grid[i]) { g[i] = a.grid[i]; changed = true; }
        }
        if (changed) {
          st = propagate(g, new Uint8Array(H).fill(1), new Uint8Array(W).fill(1));
          if (st !== 0) return st;
        }
      }
      if (changed) moved = true;
    }
  }
  return 0;
}

function branchCell(g: Int8Array): number {
  let best = -1, bestCount = 1e9;
  for (let y = 0; y < H; y++) {
    let n = 0, first = -1;
    for (let x = 0; x < W; x++) if (g[y * W + x] === U) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  for (let x = 0; x < W; x++) {
    let n = 0, first = -1;
    for (let y = 0; y < H; y++) if (g[y * W + x] === U) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  return best;
}

function solve(g: Int8Array): boolean {
  const st = probe(g);
  if (st === 1) return true;
  if (st < 0) return false;
  const cell = branchCell(g);
  for (const v of [F, E]) {
    const h = g.slice();
    h[cell] = v;
    if (solve(h)) { g.set(h); return true; }
  }
  return false;
}

let totalWork = 0;
for (const id of fs.readdirSync(I).sort()) {
  const p = parse(fs.readFileSync(I + '/' + id + '/puzzle.txt', 'utf8'));
  W = p.W; H = p.H; ROWS = p.rows; COLS = p.cols; work = 0; budget = 120000; overBudget = false;
  const g = new Int8Array(W * H);
  if (totalWork < 500000) {
    try { solve(g); } catch (e) { /* over budget: keep best-effort grid */ }
    totalWork += work;
  }
  const out = [];
  for (let y = 0; y < H; y++) {
    let s = '';
    for (let x = 0; x < W; x++) s += g[y * W + x] === F ? '#' : '.';
    out.push(s);
  }
  fs.mkdirSync(O + '/' + id, { recursive: true });
  fs.writeFileSync(O + '/' + id + '/solution.txt', out.join('\n') + '\n');
}
