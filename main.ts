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
const logSig = (x) => (x >= 0 ? -Math.log1p(Math.exp(-x)) : x - Math.log1p(Math.exp(x)));

let W, H, ROWC, COLC;
let FW, BW, PREF, DIFF, LINE;
let Q, DROW, DCOL, QH, QT;
let F0, F1, PF, FWf, BWf, PRE, PREN;
let WORK = 0;
const WORKCAP = 600000;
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
  PRE = new Float64Array(maxL + 1);
  PREN = new Int16Array(maxL + 1);
}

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
    if (WORK >= WORKCAP) return 'budget';
    if (ctr.n >= ctr.cap) return 'budget';
    const id = Q[QH++];
    const isRow = id < H;
    const idx = isRow ? id : id - H;
    if (isRow) DROW[idx] = 0;
    else DCOL[idx] = 0;
    const L = lineGet(st, isRow, idx);
    const clues = isRow ? ROWC[idx] : COLC[idx];
    ctr.n++;
    WORK++;
    const r = solveLine(L, clues);
    if (r < 0) return 'contradiction';
    if (r > 0) linePut(st, isRow, idx, L);
  }
  return st.unk === 0 ? 'solved' : 'stuck';
}

function sumMarginals(L, clues) {
  const k = clues.length, K1 = k + 1;
  for (let j = 0; j < L; j++) {
    if (LINE[j] === FILLED) { F1[j] = 1; F0[j] = 0; }
    else if (LINE[j] === EMPTY) { F1[j] = 0; F0[j] = 1; }
    else { const p = sigmoid(INLO[j]); F1[j] = p; F0[j] = 1 - p; }
  }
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

function maxLogOdds(L, clues) {
  const k = clues.length, K1 = k + 1;
  const NEG = -Infinity;
  for (let j = 0; j < L; j++) {
    if (LINE[j] === FILLED) { F1[j] = 0; F0[j] = NEG; }
    else if (LINE[j] === EMPTY) { F1[j] = NEG; F0[j] = 0; }
    else { F1[j] = logSig(INLO[j]); F0[j] = logSig(-INLO[j]); }
  }
  PRE[0] = 0;
  PREN[0] = 0;
  for (let i = 0; i < L; i++) {
    PRE[i + 1] = PRE[i] + (F1[i] === NEG ? 0 : F1[i]);
    PREN[i + 1] = PREN[i] + (F1[i] === NEG ? 1 : 0);
  }
  const blockSum = (s, e) => (PREN[e] - PREN[s] > 0 ? NEG : PRE[e] - PRE[s]);
  FWf.fill(NEG);
  BWf.fill(NEG);
  FWf[0] = 0;
  for (let i = 1; i <= L; i++) {
    for (let b = 0; b <= k; b++) {
      let v = FWf[(i - 1) * K1 + b] + F0[i - 1];
      if (b > 0) {
        const c = clues[b - 1], s = i - c;
        if (s >= 0) {
          const preW = s === 0 ? (b - 1 === 0 ? 0 : NEG) : FWf[(s - 1) * K1 + b - 1] + F0[s - 1];
          const bv = preW + blockSum(s, i);
          if (bv > v) v = bv;
        }
      }
      FWf[i * K1 + b] = v;
    }
  }
  if (FWf[L * K1 + k] === NEG) return false;
  BWf[L * K1] = 0;
  for (let i = L - 1; i >= 0; i--) {
    for (let b = 0; b <= k; b++) {
      let v = BWf[(i + 1) * K1 + b] + F0[i];
      if (b > 0) {
        const c = clues[k - b], e = i + c;
        if (e <= L) {
          const suf = e === L ? (b - 1 === 0 ? 0 : NEG) : BWf[(e + 1) * K1 + b - 1] + F0[e];
          const bv = suf + blockSum(i, e);
          if (bv > v) v = bv;
        }
      }
      BWf[i * K1 + b] = v;
    }
  }
  for (let j = 0; j < L; j++) {
    let m0 = NEG;
    for (let b = 0; b <= k; b++) {
      const v = FWf[j * K1 + b] + BWf[(j + 1) * K1 + k - b];
      if (v > m0) m0 = v;
    }
    m0 += F0[j];
    let m1 = NEG;
    for (let b = 0; b < k; b++) {
      const c = clues[b];
      for (let s = Math.max(0, j - c + 1); s <= Math.min(j, L - c); s++) {
        const e = s + c;
        const preW = s === 0 ? (b === 0 ? 0 : NEG) : FWf[(s - 1) * K1 + b] + F0[s - 1];
        if (preW === NEG) continue;
        const suf = e === L ? (k - b - 1 === 0 ? 0 : NEG) : BWf[(e + 1) * K1 + k - b - 1] + F0[e];
        if (suf === NEG) continue;
        const v = preW + blockSum(s, e) + suf;
        if (v > m1) m1 = v;
      }
    }
    PF[j] = (m1 - m0) - INLO[j];
  }
  return true;
}

let INLO;

function bpPhase(max, maxIters, tol, damp) {
  let iters = 0, maxDelta = 0;
  for (let it = 0; it < maxIters; it++) {
    if (WORK >= WORKCAP) return { iters, contradiction: false, budget: true };
    iters++;
    maxDelta = 0;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) { LINE[x] = CUR.g[y * W + x]; INLO[x] = CLO[y * W + x]; }
      const ok = max ? maxLogOdds(W, ROWC[y]) : sumMarginals(W, ROWC[y]);
      if (!ok) return { iters, contradiction: true };
      for (let x = 0; x < W; x++) {
        if (CUR.g[y * W + x] !== UNKNOWN) continue;
        const idx = y * W + x;
        let lo;
        if (max) {
          lo = clamp(PF[x], -20, 20);
        } else {
          const pIn = clamp(sigmoid(CLO[idx]), 1e-6, 1 - 1e-6);
          const pOut = clamp(PF[x], 1e-6, 1 - 1e-6);
          lo = clamp(logit(pOut) - logit(pIn), -20, 20);
        }
        const nv = damp * RLO[idx] + (1 - damp) * lo;
        maxDelta = Math.max(maxDelta, Math.abs(nv - RLO[idx]));
        RLO[idx] = nv;
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) { LINE[y] = CUR.g[y * W + x]; INLO[y] = RLO[y * W + x]; }
      const ok = max ? maxLogOdds(H, COLC[x]) : sumMarginals(H, COLC[x]);
      if (!ok) return { iters, contradiction: true };
      for (let y = 0; y < H; y++) {
        if (CUR.g[y * W + x] !== UNKNOWN) continue;
        const idx = y * W + x;
        let lo;
        if (max) {
          lo = clamp(PF[y], -20, 20);
        } else {
          const pIn = clamp(sigmoid(RLO[idx]), 1e-6, 1 - 1e-6);
          const pOut = clamp(PF[y], 1e-6, 1 - 1e-6);
          lo = clamp(logit(pOut) - logit(pIn), -20, 20);
        }
        const nv = damp * CLO[idx] + (1 - damp) * lo;
        maxDelta = Math.max(maxDelta, Math.abs(nv - CLO[idx]));
        CLO[idx] = nv;
      }
    }
    WORK += W + H;
    if (maxDelta < tol) break;
  }
  return { iters, contradiction: false };
}

let CUR;

function runBP(iters, tol, damp) {
  let n = 0;
  const a = bpPhase(false, iters, tol, damp);
  n += a.iters;
  if (a.contradiction) return { iters: n, contradiction: true, budget: false };
  if (a.budget) return { iters: n, contradiction: false, budget: true };
  const b = bpPhase(true, iters, tol, damp);
  n += b.iters;
  return { iters: n, contradiction: b.contradiction, budget: !!b.budget };
}

function checkSolution(g) {
  const lineOk = (cells, clues) => {
    const runs = [];
    let run = 0;
    for (const c of cells) { if (c === FILLED) run++; else if (run) { runs.push(run); run = 0; } }
    if (run) runs.push(run);
    if (runs.length !== clues.length) return false;
    for (let i = 0; i < runs.length; i++) if (runs[i] !== clues[i]) return false;
    return true;
  };
  for (let y = 0; y < H; y++) {
    const row = [];
    for (let x = 0; x < W; x++) row.push(g[y * W + x]);
    if (!lineOk(row, ROWC[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    const col = [];
    for (let y = 0; y < H; y++) col.push(g[y * W + x]);
    if (!lineOk(col, COLC[x])) return false;
  }
  return true;
}

function decodeCheck(st, dec) {
  for (let i = 0; i < W * H; i++) {
    dec[i] = st.g[i] !== UNKNOWN ? st.g[i] : (sigmoid(RLO[i] + CLO[i]) >= 0.5 ? FILLED : EMPTY);
  }
  return checkSolution(dec);
}

function dfsFallback(st, allSeeds, maxNodes) {
  const stack = [];
  let nodes = 0;
  const ctr = { n: 0, cap: 2000000 };
  const dec = new Int8Array(W * H);
  let endgameSeeded = false;
  CUR = st;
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
    if (WORK >= WORKCAP) return false;
    if (st.unk === 0) return true;
    const endgame = st.unk <= 120;
    let best = -1, bestB = 0.5;
    if (!endgame) {
      const bp = runBP(3, 0.02, 0.5);
      if (bp.budget) return false;
      if (bp.contradiction) {
        const bt = backtrack();
        if (bt === 'solved') return true;
        if (bt === false) return false;
        continue;
      }
      if (decodeCheck(st, dec)) { st.g.set(dec); st.unk = 0; return true; }
      let bestConf = -1;
      for (let i = 0; i < W * H; i++) {
        if (st.g[i] !== UNKNOWN) continue;
        const b = sigmoid(RLO[i] + CLO[i]);
        const conf = Math.abs(b - 0.5);
        if (conf > bestConf) { bestConf = conf; best = i; bestB = b; }
      }
    } else {
      if (!endgameSeeded) {
        endgameSeeded = true;
        const bp0 = runBP(3, 0.02, 0.5);
        if (bp0.budget) return false;
        if (bp0.contradiction) {
          const bt = backtrack();
          if (bt === 'solved') return true;
          if (bt === false) return false;
          continue;
        }
        if (decodeCheck(st, dec)) { st.g.set(dec); st.unk = 0; return true; }
      }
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
  INLO = new Float64Array(maxL);
  Q = new Int32Array(W * H + H + W + 16);
  DROW = new Uint8Array(H);
  DCOL = new Uint8Array(W);
  RLO = new Float64Array(W * H);
  CLO = new Float64Array(W * H);
  const grid = new Int8Array(W * H).fill(UNKNOWN);
  const st = makeState(grid);
  CUR = st;
  const allSeeds = [];
  for (let y = 0; y < H; y++) allSeeds.push(y);
  for (let x = 0; x < W; x++) allSeeds.push(H + x);
  const ctr = { n: 0, cap: 2000000 };
  const dec = new Int8Array(W * H);
  let r = propagate(st, ctr, allSeeds);
  if (r === 'solved') return st.g;
  if (r !== 'stuck') return st.g;
  const snap0 = cloneState(st);
  let stallRounds = 0;
  let decWhy = 'round-cap';
  for (let round = 0; round < 400; round++) {
    const unkBefore = st.unk;
    const bp = runBP(30, 0.02, 0.5);
    if (bp.contradiction) { decWhy = 'contradiction'; break; }
    if (bp.budget) break;
    if (decodeCheck(st, dec)) { st.g.set(dec); st.unk = 0; return st.g; }
    const batch = [];
    let best = -1, bestConf = -1, bestB = 0.5;
    for (let i = 0; i < W * H; i++) {
      if (st.g[i] !== UNKNOWN) continue;
      const b = sigmoid(RLO[i] + CLO[i]);
      const conf = Math.abs(b - 0.5);
      if (conf > bestConf) { bestConf = conf; best = i; bestB = b; }
      const br = sigmoid(RLO[i]), bc = sigmoid(CLO[i]);
      if (br >= 0.9 && bc >= 0.9) batch.push([i, FILLED, Math.min(br, bc) - 0.5]);
      else if (br <= 0.1 && bc <= 0.1) batch.push([i, EMPTY, 0.5 - Math.max(br, bc)]);
    }
    if (best === -1) break;
    batch.sort((a, b) => b[2] - a[2]);
    const fixes = batch.length ? batch.slice(0, 200).map(([i, v]) => [i, v]) : [[best, bestB >= 0.5 ? FILLED : EMPTY]];
    let bad = false;
    for (let i = 0; i < fixes.length; i += 25) {
      const sub = fixes.slice(i, i + 25);
      const snap = cloneState(st);
      let clash = false;
      for (const [c, v] of sub) {
        if (st.g[c] !== UNKNOWN) {
          if (st.g[c] !== v) { clash = true; break; }
        } else setCell(st, c, v);
      }
      if (clash) {
        st.g.set(snap.g);
        st.runk.set(snap.runk);
        st.cunk.set(snap.cunk);
        st.unk = snap.unk;
        bad = true;
        break;
      }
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
    if (bad) { decWhy = 'contradiction'; break; }
    if (st.unk === 0) return st.g;
    if (fixes.length <= 1 && unkBefore - st.unk < 5) {
      if (++stallRounds >= 3) { decWhy = 'stall'; break; }
    } else stallRounds = 0;
  }
  if (st.unk === 0) return st.g;
  if (WORK >= WORKCAP) {
    if (decodeCheck(st, dec)) { st.g.set(dec); st.unk = 0; }
    return st.g;
  }
  if (decWhy === 'contradiction') {
    st.g.set(snap0.g);
    st.runk.set(snap0.runk);
    st.cunk.set(snap0.cunk);
    st.unk = snap0.unk;
  }
  const maxDim = Math.max(W, H);
  const maxNodes = maxDim <= 30 ? 2000 : maxDim <= 50 ? 1500 : 800;
  RLO.fill(0);
  CLO.fill(0);
  dfsFallback(st, allSeeds, maxNodes);
  if (st.unk > 0 && decodeCheck(st, dec)) { st.g.set(dec); st.unk = 0; }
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
