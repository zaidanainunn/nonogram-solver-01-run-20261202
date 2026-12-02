// Nonogram solver v2 — BP-guided search.
// Architecture: exact-DP line solving (worklist, to a fixed point) ->
// loopy belief propagation (exact-DP factor messages, Float64) ->
// agreement decimation (fix cells where the row and column messages each
// confidently agree) -> BP-guided DFS fallback (one cell per node,
// chronological backtracking, line-based branching in the endgame).
// All budgets are deterministic work counts (line-solve calls, BP sweeps,
// DFS nodes) — never the wall clock — and there is no randomness, so two
// runs agree byte for byte. Unknown cells are answered '.' (a wrong grid
// scores 0 for that puzzle but the entry still passes the format).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;
const IN_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
const sigmoid = (x) => 1 / (1 + Math.exp(-x));
const logit = (p) => Math.log(p / (1 - p));

// Per-puzzle globals (set by solvePuzzle).
let W, H, ROWC, COLC;
// Line-solve scratch (boolean DP).
let FW, BW, PREF, DIFF, LINE;
// Worklist.
let Q, DROW, DCOL, QH, QT;
// BP scratch.
let F0, F1, PF, FWf, BWf;
// BP messages (log-odds), persistent across rounds within a puzzle.
let RLO, CLO;

function allocScratch(maxL, maxK) {
  FW = new Uint8Array((maxL + 1) * (maxK + 1));
  BW = new Uint8Array((maxL + 1) * (maxK + 1));
  PREF = new Int16Array(maxL + 1);
  DIFF = new Int16Array(maxL + 2);
  LINE = new Int8Array(maxL);
  F0 = new Float64Array(maxL);
  F1 = new Float64Array(maxL);
  PF = new Float64Array(maxL);
  FWf = new Float64Array((maxL + 1) * (maxK + 1));
  BWf = new Float64Array((maxL + 1) * (maxK + 1));
}

// Solve one line in place in LINE (length L, block lengths in clues).
// Returns the number of cells forced, or -1 when no placement fits.
function solveLine(L, clues) {
  const k = clues.length;
  const K1 = k + 1;
  const SZ = (L + 1) * K1;
  PREF[0] = 0;
  for (let i = 0; i < L; i++) PREF[i + 1] = PREF[i] + (LINE[i] === EMPTY ? 1 : 0);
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

// Grid state: g (Int8Array), runk/cunk (unknown counts per row/col), unk.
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

// Worklist propagation from the seed lines. Returns 'solved' | 'stuck' |
// 'contradiction' | 'budget'. ctr counts line-solve calls against ctr.cap.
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

// Weighted DP: per-cell filled marginals of one line, given per-cell
// factors F0/F1 (empty/filled). Writes PF, returns false when no placement
// has positive weight (line unsatisfiable under the known cells).
function lineMarginals(L, clues) {
  const k = clues.length, K1 = k + 1;
  const blockProd = (s, e) => {
    let p = 1;
    for (let t = s; t < e; t++) { if (F1[t] === 0) return 0; p *= F1[t]; }
    return p;
  };
  FWf.fill(0);
  FWf[0] = 1;
  for (let i = 1; i <= L; i++) {
    for (let b = 0; b <= k; b++) {
      let v = FWf[(i - 1) * K1 + b] * F0[i - 1];
      if (b > 0) {
        const c = clues[b - 1], s = i - c;
        if (s >= 0) {
          const bp = blockProd(s, i);
          if (bp > 0) {
            const preW = s === 0 ? FWf[b - 1] : FWf[(s - 1) * K1 + b - 1] * F0[s - 1];
            v += preW * bp;
          }
        }
      }
      FWf[i * K1 + b] = v;
    }
  }
  const Z = FWf[L * K1 + k];
  if (!(Z > 0)) return false;
  BWf.fill(0);
  BWf[L * K1] = 1;
  for (let i = L - 1; i >= 0; i--) {
    for (let b = 0; b <= k; b++) {
      let v = BWf[(i + 1) * K1 + b] * F0[i];
      if (b > 0) {
        const c = clues[k - b], e = i + c;
        if (e <= L) {
          const bp = blockProd(i, e);
          if (bp > 0) {
            const suf = e === L ? BWf[L * K1 + b - 1] : BWf[(e + 1) * K1 + b - 1] * F0[e];
            v += bp * suf;
          }
        }
      }
      BWf[i * K1 + b] = v;
    }
  }
  for (let j = 0; j < L; j++) {
    let m0 = 0;
    for (let b = 0; b <= k; b++) m0 += FWf[j * K1 + b] * BWf[(j + 1) * K1 + k - b];
    m0 *= F0[j];
    let m1 = 0;
    for (let b = 0; b < k; b++) {
      const c = clues[b];
      for (let s = Math.max(0, j - c + 1); s <= Math.min(j, L - c); s++) {
        const e = s + c;
        const bp = blockProd(s, e);
        if (bp === 0) continue;
        const A = s === 0 ? (b === 0 ? 1 : 0) : FWf[(s - 1) * K1 + b] * F0[s - 1];
        if (A === 0) continue;
        const B = e === L ? (k - b - 1 === 0 ? 1 : 0) : BWf[(e + 1) * K1 + k - b - 1] * F0[e];
        if (B === 0) continue;
        m1 += A * bp * B;
      }
    }
    PF[j] = m1 / (m0 + m1);
  }
  return true;
}

// Loopy BP: iterate row/column factor messages (log-odds, damped, warm
// start). Returns {iters, contradiction}.
function runBP(st, maxIters, tol, damp) {
  let iters = 0, maxDelta = 0;
  for (let it = 0; it < maxIters; it++) {
    iters++;
    maxDelta = 0;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const cell = st.g[y * W + x];
        if (cell === FILLED) { F1[x] = 1; F0[x] = 0; }
        else if (cell === EMPTY) { F1[x] = 0; F0[x] = 1; }
        else { const p = sigmoid(CLO[y * W + x]); F1[x] = p; F0[x] = 1 - p; }
      }
      if (!lineMarginals(W, ROWC[y])) return { iters, contradiction: true };
      for (let x = 0; x < W; x++) {
        if (st.g[y * W + x] !== UNKNOWN) continue;
        const pIn = clamp(sigmoid(CLO[y * W + x]), 1e-6, 1 - 1e-6);
        const pOut = clamp(PF[x], 1e-6, 1 - 1e-6);
        const lo = clamp(logit(pOut) - logit(pIn), -20, 20);
        const idx = y * W + x;
        const nv = damp * RLO[idx] + (1 - damp) * lo;
        maxDelta = Math.max(maxDelta, Math.abs(nv - RLO[idx]));
        RLO[idx] = nv;
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) {
        const cell = st.g[y * W + x];
        if (cell === FILLED) { F1[y] = 1; F0[y] = 0; }
        else if (cell === EMPTY) { F1[y] = 0; F0[y] = 1; }
        else { const p = sigmoid(RLO[y * W + x]); F1[y] = p; F0[y] = 1 - p; }
      }
      if (!lineMarginals(H, COLC[x])) return { iters, contradiction: true };
      for (let y = 0; y < H; y++) {
        if (st.g[y * W + x] !== UNKNOWN) continue;
        const pIn = clamp(sigmoid(RLO[y * W + x]), 1e-6, 1 - 1e-6);
        const pOut = clamp(PF[y], 1e-6, 1 - 1e-6);
        const lo = clamp(logit(pOut) - logit(pIn), -20, 20);
        const idx = y * W + x;
        const nv = damp * CLO[idx] + (1 - damp) * lo;
        maxDelta = Math.max(maxDelta, Math.abs(nv - CLO[idx]));
        CLO[idx] = nv;
      }
    }
    if (maxDelta < tol) break;
  }
  return { iters, contradiction: false };
}

// Verify a full grid against all clues.
function checkSolution(g, pz) {
  const { width: w, height: h } = pz;
  const lineOk = (cells, clues) => {
    const runs = [];
    let run = 0;
    for (const c of cells) { if (c === FILLED) run++; else if (run) { runs.push(run); run = 0; } }
    if (run) runs.push(run);
    if (runs.length !== clues.length) return false;
    for (let i = 0; i < runs.length; i++) if (runs[i] !== clues[i]) return false;
    return true;
  };
  for (let y = 0; y < h; y++) {
    const row = [];
    for (let x = 0; x < w; x++) row.push(g[y * w + x]);
    if (!lineOk(row, pz.rows[y])) return false;
  }
  for (let x = 0; x < w; x++) {
    const col = [];
    for (let y = 0; y < h; y++) col.push(g[y * w + x]);
    if (!lineOk(col, pz.cols[x])) return false;
  }
  return true;
}

// BP-guided DFS fallback (chronological backtracking). Node budget caps the
// work. Returns true when the state ends solved.
function dfsFallback(st, allSeeds, maxNodes) {
  const stack = [];
  let nodes = 0;
  const ctr = { n: 0, cap: 2000000 };
  const backtrack = () => {
    while (stack.length) {
      const f = stack[stack.length - 1];
      if (!f.flipped) {
        f.flipped = true;
        nodes++;
        const t = f.snap;
        st.g.set(t.g);
        st.runk.set(t.runk);
        st.cunk.set(t.cunk);
        st.unk = t.unk;
        RLO.set(f.rlo);
        CLO.set(f.clo);
        setCell(st, f.cell, 1 - f.value);
        const r2 = propagate(st, ctr, [f.y, H + f.x]);
        if (r2 === 'solved') return 'solved';
        if (r2 !== 'contradiction') return 'ok';
        continue;
      }
      stack.pop();
    }
    return false;
  };
  while (nodes < maxNodes) {
    if (st.unk === 0) return true;
    const endgame = st.unk <= 120;
    let best = -1, bestB = 0.5;
    if (!endgame) {
      const bp = runBP(st, 30, 0.02, 0.5);
      if (bp.contradiction) {
        const bt = backtrack();
        if (bt === 'solved') return true;
        if (bt === false) return false;
        continue;
      }
      let bestConf = -1;
      for (let i = 0; i < W * H; i++) {
        if (st.g[i] !== UNKNOWN) continue;
        const b = sigmoid(RLO[i] + CLO[i]);
        const conf = Math.abs(b - 0.5);
        if (conf > bestConf) { bestConf = conf; best = i; bestB = b; }
      }
    } else {
      let bi = -1, bn = Infinity, isRow = true;
      for (let y = 0; y < H; y++) {
        if (st.runk[y] > 0 && st.runk[y] < bn) { bn = st.runk[y]; bi = y; isRow = true; }
      }
      for (let x = 0; x < W; x++) {
        if (st.cunk[x] > 0 && st.cunk[x] < bn) { bn = st.cunk[x]; bi = x; isRow = false; }
      }
      if (isRow) {
        for (let x = 0; x < W; x++) {
          if (st.g[bi * W + x] === UNKNOWN) { best = bi * W + x; break; }
        }
      } else {
        for (let y = 0; y < H; y++) {
          if (st.g[y * W + bi] === UNKNOWN) { best = y * W + bi; break; }
        }
      }
      // Value order from the most recent BP beliefs (audit suggestion 2:
      // bestB used to stay 0.5 here, so the endgame always tried FILLED
      // first). The beliefs are from the last non-endgame BP run, which is
      // the state a few decisions ago — fresh enough for ordering.
      if (best !== -1) bestB = sigmoid(RLO[best] + CLO[best]);
    }
    if (best === -1) return true;
    const v = bestB >= 0.5 ? FILLED : EMPTY;
    const y = (best / W) | 0, x = best - y * W;
    stack.push({
      snap: cloneState(st), rlo: RLO.slice(), clo: CLO.slice(),
      cell: best, value: v, flipped: false, y, x,
    });
    nodes++;
    setCell(st, best, v);
    const r2 = propagate(st, ctr, [y, H + x]);
    if (r2 === 'solved') return true;
    if (r2 === 'contradiction') {
      const bt = backtrack();
      if (bt === 'solved') return true;
      if (bt === false) return false;
    }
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
  RLO = new Float64Array(W * H);
  CLO = new Float64Array(W * H);
  const grid = new Int8Array(W * H).fill(UNKNOWN);
  const st = makeState(grid);
  const allSeeds = [];
  for (let y = 0; y < H; y++) allSeeds.push(y);
  for (let x = 0; x < W; x++) allSeeds.push(H + x);
  const ctr = { n: 0, cap: 2000000 };
  let r = propagate(st, ctr, allSeeds);
  if (r === 'solved') return st.g;
  if (r !== 'stuck') return st.g;
  // Agreement decimation: fix cells where the row and column messages each
  // confidently agree; apply in subgroups of 25 so one bad subgroup does not
  // discard the whole round's progress.
  const maxDim = Math.max(W, H);
  for (let round = 0; round < 400; round++) {
    const bp = runBP(st, 30, 0.02, 0.5);
    if (bp.contradiction) break;
    const batch = [];
    for (let i = 0; i < W * H; i++) {
      if (st.g[i] !== UNKNOWN) continue;
      const br = sigmoid(RLO[i]), bc = sigmoid(CLO[i]);
      const conf = Math.min(Math.abs(br - 0.5), Math.abs(bc - 0.5));
      if (br >= 0.9 && bc >= 0.9) batch.push([i, FILLED, conf]);
      else if (br <= 0.1 && bc <= 0.1) batch.push([i, EMPTY, conf]);
    }
    if (!batch.length) {
      // No confident cell: take the single most-confident one.
      let best = -1, bestConf = -1, bestB = 0.5;
      for (let i = 0; i < W * H; i++) {
        if (st.g[i] !== UNKNOWN) continue;
        const b = sigmoid(RLO[i] + CLO[i]);
        const conf = Math.abs(b - 0.5);
        if (conf > bestConf) { bestConf = conf; best = i; bestB = b; }
      }
      if (best === -1) break;
      batch.push([best, bestB >= 0.5 ? FILLED : EMPTY, bestConf]);
    }
    batch.sort((a, b) => b[2] - a[2]);
    const fixes = batch.slice(0, 200);
    let bad = false;
    for (let i = 0; i < fixes.length; i += 25) {
      const sub = fixes.slice(i, i + 25);
      const snap = cloneState(st);
      for (const [c, v] of sub) setCell(st, c, v);
      const r2 = propagate(st, ctr, allSeeds);
      if (r2 === 'solved') return st.g;
      if (r2 === 'contradiction') {
        st.g.set(snap.g);
        st.runk.set(snap.runk);
        st.cunk.set(snap.cunk);
        st.unk = snap.unk;
        bad = true;
        break;
      }
    }
    if (bad) break;
    if (st.unk === 0) return st.g;
  }
  if (st.unk === 0) return st.g;
  // DFS fallback on the residual (bounded nodes by size).
  const maxNodes = maxDim <= 30 ? 2000 : maxDim <= 50 ? 1500 : 800;
  RLO.fill(0);
  CLO.fill(0);
  dfsFallback(st, allSeeds, maxNodes);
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
