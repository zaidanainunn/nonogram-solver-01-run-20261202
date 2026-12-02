// Nonogram solver v1 — fresh implementation, written in this session.
// Architecture: exact DP line solving (a cell is forced only when every
// consistent placement of its line agrees) driven to a fixed point by a
// worklist, then probing (puzzles <= 50 a side only), then budgeted
// depth-first search over the line with the fewest unknowns. Budgets are
// deterministic work counts (line-solve calls), never the wall clock, and
// there is no randomness anywhere, so two runs agree byte for byte.
// Expected practice score 600,000 (i001-i006 solved; i007-i010 score 0).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

const IN_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---- per-puzzle state (module-level scratch, reused, never allocated hot) ----
let W, H, ROWC, COLC;
let FW, BW, PREF, DIFF, LINE, Q, DROW, DCOL;
let QH, QT;

function allocScratch(maxL, maxK) {
  FW = new Uint8Array((maxL + 1) * (maxK + 1));
  BW = new Uint8Array((maxL + 1) * (maxK + 1));
  PREF = new Int16Array(maxL + 1);
  DIFF = new Int16Array(maxL + 2);
  LINE = new Int8Array(maxL);
}

// Solve one line in place in LINE (length L, block lengths in clues).
// Returns the number of cells forced, or -1 when no placement fits.
function solveLine(L, clues) {
  const k = clues.length;
  const K1 = k + 1;
  const SZ = (L + 1) * K1;
  PREF[0] = 0;
  for (let i = 0; i < L; i++) PREF[i + 1] = PREF[i] + (LINE[i] === EMPTY ? 1 : 0);
  // fwd[i][b]: first b blocks fit inside cells [0, i).
  FW.fill(0, 0, SZ);
  FW[0] = 1;
  for (let i = 1; i <= L; i++) {
    const base = i * K1, prev = (i - 1) * K1;
    for (let b = 0; b <= k; b++) {
      let v = 0;
      if (LINE[i - 1] !== FILLED && FW[prev + b]) v = 1;
      if (b > 0) {
        const c = clues[b - 1], j = i - c;
        if (j >= 0 && PREF[i] - PREF[j] === 0) {
          if (j === 0 ? FW[b - 1] : (LINE[j - 1] !== FILLED && FW[(j - 1) * K1 + (b - 1)])) v = 1;
        }
      }
      FW[base + b] = v;
    }
  }
  if (!FW[L * K1 + k]) return -1;
  // bwd[i][b]: last b blocks fit inside cells [i, L).
  BW.fill(0, 0, SZ);
  BW[L * K1] = 1;
  for (let i = L - 1; i >= 0; i--) {
    const base = i * K1, next = (i + 1) * K1;
    for (let b = 0; b <= k; b++) {
      let v = 0;
      if (LINE[i] !== FILLED && BW[next + b]) v = 1;
      if (b > 0) {
        const c = clues[k - b], e = i + c;
        if (e <= L && PREF[e] - PREF[i] === 0) {
          if (e === L ? BW[L * K1 + (b - 1)] : (LINE[e] !== FILLED && BW[(e + 1) * K1 + (b - 1)])) v = 1;
        }
      }
      BW[base + b] = v;
    }
  }
  // Every valid start of every block; a cell some start covers can be filled.
  DIFF.fill(0, 0, L + 1);
  for (let b = 0; b < k; b++) {
    const c = clues[b];
    for (let s = 0; s + c <= L; s++) {
      if (PREF[s + c] - PREF[s] !== 0) continue;
      const preOK = s === 0 ? FW[b] : (LINE[s - 1] !== FILLED && FW[(s - 1) * K1 + b]);
      if (!preOK) continue;
      const e = s + c;
      const sufOK = e === L ? BW[L * K1 + (k - b - 1)] : (LINE[e] !== FILLED && BW[(e + 1) * K1 + (k - b - 1)]);
      if (!sufOK) continue;
      DIFF[s]++;
      DIFF[e]--;
    }
  }
  let changed = 0;
  let cover = 0;
  for (let i = 0; i < L; i++) {
    cover += DIFF[i];
    let canEmpty = 0;
    if (LINE[i] !== FILLED) {
      for (let b = 0; b <= k; b++) {
        if (FW[i * K1 + b] && BW[(i + 1) * K1 + (k - b)]) { canEmpty = 1; break; }
      }
    }
    const canFilled = LINE[i] !== EMPTY && cover > 0 ? 1 : 0;
    if (LINE[i] === UNKNOWN) {
      if (!canEmpty && !canFilled) return -1;
      if (!canEmpty) { LINE[i] = FILLED; changed++; }
      else if (!canFilled) { LINE[i] = EMPTY; changed++; }
    } else if (LINE[i] === FILLED) {
      if (!canFilled) return -1;
    } else if (!canEmpty) {
      return -1;
    }
  }
  return changed;
}

function makeState(grid) {
  const runk = new Int16Array(H), cunk = new Int16Array(W);
  let unk = 0;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) { runk[y]++; cunk[x]++; unk++; }
    }
  }
  return { g: grid, runk, cunk, unk };
}

function cloneState(st) {
  return { g: st.g.slice(), runk: st.runk.slice(), cunk: st.cunk.slice(), unk: st.unk };
}

function setCell(st, cell, v) {
  st.g[cell] = v;
  const y = (cell / W) | 0, x = cell - y * W;
  st.runk[y]--;
  st.cunk[x]--;
  st.unk--;
}

function lineGet(st, isRow, idx) {
  if (isRow) {
    for (let x = 0; x < W; x++) LINE[x] = st.g[idx * W + x];
    return W;
  }
  for (let y = 0; y < H; y++) LINE[y] = st.g[y * W + idx];
  return H;
}

function linePut(st, isRow, idx, L) {
  if (isRow) {
    for (let x = 0; x < W; x++) {
      if (LINE[x] !== st.g[idx * W + x]) {
        st.g[idx * W + x] = LINE[x];
        st.runk[idx]--;
        st.cunk[x]--;
        st.unk--;
        if (!DCOL[x]) { DCOL[x] = 1; Q[QT++] = H + x; }
      }
    }
  } else {
    for (let y = 0; y < H; y++) {
      if (LINE[y] !== st.g[y * W + idx]) {
        st.g[y * W + idx] = LINE[y];
        st.runk[y]--;
        st.cunk[idx]--;
        st.unk--;
        if (!DROW[y]) { DROW[y] = 1; Q[QT++] = y; }
      }
    }
  }
}

// Worklist propagation from the seed lines. ctr counts line-solve calls
// against ctr.cap; returns 'solved' | 'stuck' | 'contradiction' | 'budget'.
function propagate(st, ctr, seeds) {
  QH = 0;
  QT = 0;
  DROW.fill(0);
  DCOL.fill(0);
  for (const id of seeds) {
    if (id < H) {
      if (!DROW[id]) { DROW[id] = 1; Q[QT++] = id; }
    } else if (!DCOL[id - H]) {
      DCOL[id - H] = 1;
      Q[QT++] = id;
    }
  }
  while (QH < QT) {
    if (ctr.n >= ctr.cap) return 'budget';
    const id = Q[QH++];
    const isRow = id < H;
    const idx = isRow ? id : id - H;
    if (isRow) DROW[idx] = 0;
    else DCOL[idx] = 0;
    const L = lineGet(st, isRow, idx);
    const clues = isRow ? ROWC[idx] : COLC[idx];
    ctr.n++;
    const r = solveLine(L, clues);
    if (r < 0) return 'contradiction';
    if (r > 0) linePut(st, isRow, idx, L);
  }
  return st.unk === 0 ? 'solved' : 'stuck';
}

// Probing: repeat passes over unknown cells until a pass forces nothing.
// For each cell, try both values. If a trial solves, adopt it. If one
// trial contradicts, adopt the other trial's grid (it holds the forced
// value plus everything its propagation derived). If neither contradicts,
// every cell both trials agree on is forced. A pass that forces nothing
// ends probing. Stops when the work budget is spent.
function adopt(st, t) {
  st.g.set(t.g);
  st.runk.set(t.runk);
  st.cunk.set(t.cunk);
  st.unk = t.unk;
}

function probePhase(st, ctr) {
  const n = W * H;
  for (;;) {
    const before = st.unk;
    for (let cell = 0; cell < n; cell++) {
      if (ctr.n >= ctr.cap) return 'budget';
      if (st.g[cell] !== UNKNOWN) continue;
      const y = (cell / W) | 0, x = cell - y * W;
      const tA = cloneState(st);
      setCell(tA, cell, FILLED);
      const rA = propagate(tA, ctr, [y, H + x]);
      if (rA === 'budget') return 'budget';
      if (rA === 'solved') { adopt(st, tA); return 'solved'; }
      const tB = cloneState(st);
      setCell(tB, cell, EMPTY);
      const rB = propagate(tB, ctr, [y, H + x]);
      if (rB === 'budget') return 'budget';
      if (rB === 'solved') { adopt(st, tB); return 'solved'; }
      if (rA === 'contradiction' && rB === 'contradiction') return 'contradiction';
      if (rA === 'contradiction') { adopt(st, tB); continue; }
      if (rB === 'contradiction') { adopt(st, tA); continue; }
      const seeds = [];
      let any = false;
      for (let i = 0; i < n; i++) {
        if (st.g[i] === UNKNOWN && tA.g[i] !== UNKNOWN && tA.g[i] === tB.g[i]) {
          setCell(st, i, tA.g[i]);
          const yy = (i / W) | 0, xx = i - yy * W;
          seeds.push(yy, H + xx);
          any = true;
        }
      }
      if (any) {
        const r2 = propagate(st, ctr, seeds);
        if (r2 === 'contradiction') return 'contradiction';
        if (r2 === 'budget') return 'budget';
        if (st.unk === 0) return 'solved';
      }
    }
    if (st.unk === 0) return 'solved';
    if (st.unk === before) return 'ok';
  }
}

const MAX_DEPTH = 400;

function dfs(st, ctr, depth, seeds) {
  const r = propagate(st, ctr, seeds);
  if (r === 'contradiction' || r === 'budget') return false;
  if (r === 'solved') return true;
  if (depth >= MAX_DEPTH) return false;
  let bi = -1, bn = Infinity, isRow = true;
  for (let y = 0; y < H; y++) {
    if (st.runk[y] > 0 && st.runk[y] < bn) { bn = st.runk[y]; bi = y; isRow = true; }
  }
  for (let x = 0; x < W; x++) {
    if (st.cunk[x] > 0 && st.cunk[x] < bn) { bn = st.cunk[x]; bi = x; isRow = false; }
  }
  let cell = -1;
  if (isRow) {
    for (let x = 0; x < W; x++) {
      if (st.g[bi * W + x] === UNKNOWN) { cell = bi * W + x; break; }
    }
  } else {
    for (let y = 0; y < H; y++) {
      if (st.g[y * W + bi] === UNKNOWN) { cell = y * W + bi; break; }
    }
  }
  const y = (cell / W) | 0, x = cell - y * W;
  for (const v of [FILLED, EMPTY]) {
    const t = cloneState(st);
    setCell(t, cell, v);
    if (dfs(t, ctr, depth + 1, [y, H + x])) {
      st.g.set(t.g);
      st.runk.set(t.runk);
      st.cunk.set(t.cunk);
      st.unk = t.unk;
      return true;
    }
    if (ctr.n >= ctr.cap) return false;
  }
  return false;
}

function solvePuzzle(puzzle) {
  W = puzzle.width;
  H = puzzle.height;
  ROWC = puzzle.rows;
  COLC = puzzle.cols;
  const maxL = Math.max(W, H);
  let maxK = 0;
  for (const c of ROWC) maxK = Math.max(maxK, c.length);
  for (const c of COLC) maxK = Math.max(maxK, c.length);
  allocScratch(maxL, maxK);
  Q = new Int32Array(W * H + H + W + 16);
  DROW = new Uint8Array(H);
  DCOL = new Uint8Array(W);
  const grid = new Int8Array(W * H).fill(UNKNOWN);
  const st = makeState(grid);
  const allSeeds = [];
  for (let y = 0; y < H; y++) allSeeds.push(y);
  for (let x = 0; x < W; x++) allSeeds.push(H + x);
  const bigCtr = { n: 0, cap: 2000000 };
  const r = propagate(st, bigCtr, allSeeds);
  if (r === 'solved') return st.g;
  if (r !== 'stuck') return st.g;
  const maxDim = Math.max(W, H);
  if (maxDim <= 50) {
    const probeCtr = { n: 0, cap: 100000 };
    const pr = probePhase(st, probeCtr);
    if (pr === 'contradiction') return st.g;
    if (st.unk === 0) return st.g;
  }
  if (st.unk === 0) return st.g;
  const dfsCap = maxDim <= 30 ? 100000 : maxDim <= 50 ? 300000 : 30000;
  const dfsCtr = { n: 0, cap: dfsCap };
  dfs(st, dfsCtr, 0, allSeeds);
  return st.g;
}

function parsePuzzle(text) {
  const lines = text.split('\n');
  const [w, h] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (s) => {
    const t = (s ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows = [], cols = [];
  for (let y = 0; y < h; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < w; x++) cols.push(clue(lines[1 + h + x]));
  return { width: w, height: h, rows, cols };
}

for (const id of readdirSync(IN_DIR).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(IN_DIR, id, 'puzzle.txt'), 'utf8'));
  const grid = solvePuzzle(puzzle);
  const out = [];
  for (let y = 0; y < H; y++) {
    let s = '';
    for (let x = 0; x < W; x++) s += grid[y * W + x] === FILLED ? '#' : '.';
    out.push(s);
  }
  mkdirSync(join(OUT_DIR, id), { recursive: true });
  writeFileSync(join(OUT_DIR, id, 'solution.txt'), out.join('\n') + '\n');
}
