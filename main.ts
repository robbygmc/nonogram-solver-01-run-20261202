import { readdirSync, readFileSync, mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// Nonogram solver: exact line solving by automaton DP, belief propagation
// over the row/column factor graph guiding an exact backtracking search,
// with probing and local search as fallback. Work is budgeted by operation
// counts, never by the clock, so two runs write identical bytes.

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = -1;

// Build an exact line solver for one clue: a small automaton DP.
// State (j, r): j blocks fully placed, r cells of block j placed so far.
// solve(line, out) writes forced values into out (UNKNOWN where both values
// remain possible) and returns false when the line has no completion.
function makeLineSolver(clue) {
  const k = clue.length;
  let maxBlock = 0;
  for (const b of clue) if (b > maxBlock) maxBlock = b;
  const stride = maxBlock + 1;
  const stateCount = (k + 1) * stride;
  const transE = new Int32Array(stateCount).fill(-1);
  const transF = new Int32Array(stateCount).fill(-1);
  const accept = new Uint8Array(stateCount);
  const revE = Array.from({ length: stateCount }, () => []);
  const revF = Array.from({ length: stateCount }, () => []);
  for (let j = 0; j <= k; j++) {
    for (let r = 0; r <= maxBlock; r++) {
      const s = j * stride + r;
      if (r === 0) transE[s] = s;
      else if (j < k && r === clue[j]) transE[s] = (j + 1) * stride;
      if (j < k && r < clue[j]) transF[s] = j * stride + r + 1;
      if (j === k ? r === 0 : j === k - 1 && r === clue[j]) accept[s] = 1;
      if (transE[s] >= 0) revE[transE[s]].push(s);
      if (transF[s] >= 0) revF[transF[s]].push(s);
    }
  }
  const cache = new Map();
  let fwdList = null;
  let fwdCount = null;
  let bwdMark = null;
  let stamp = 0;
  function solve(line, out) {
    const n = line.length;
    let key = '';
    for (let i = 0; i < n; i++) key += line[i] + 1;
    const hit = cache.get(key);
    if (hit) {
      if (!hit.ok) return false;
      out.set(hit.out);
      return true;
    }
    const need = (n + 1) * stateCount;
    if (!fwdList || fwdList.length < need) {
      fwdList = new Int32Array(need);
      fwdCount = new Int32Array(n + 1);
      bwdMark = new Int32Array(stateCount);
    }
    const mark = new Uint8Array(stateCount);
    fwdList[0] = 0;
    fwdCount[0] = 1;
    for (let i = 0; i < n; i++) {
      const cell = line[i];
      const base = i * stateCount;
      const nb = base + stateCount;
      let cnt = 0;
      mark.fill(0);
      for (let a = 0; a < fwdCount[i]; a++) {
        const s = fwdList[base + a];
        if (cell !== FILLED) {
          const t = transE[s];
          if (t >= 0 && !mark[t]) { mark[t] = 1; fwdList[nb + cnt++] = t; }
        }
        if (cell !== EMPTY) {
          const t = transF[s];
          if (t >= 0 && !mark[t]) { mark[t] = 1; fwdList[nb + cnt++] = t; }
        }
      }
      fwdCount[i + 1] = cnt;
      if (cnt === 0) {
        cache.set(key, { ok: false, out: null });
        return false;
      }
    }
    const lastBase = n * stateCount;
    let anyAccept = false;
    for (let a = 0; a < fwdCount[n]; a++) {
      if (accept[fwdList[lastBase + a]]) { anyAccept = true; break; }
    }
    if (!anyAccept) {
      cache.set(key, { ok: false, out: null });
      return false;
    }
    // Backward reachable marks per layer, kept as stamp sets in one array
    // per layer would be heavy; instead store bwd active lists like fwd.
    const bwdList = new Int32Array(need);
    const bwdCount = new Int32Array(n + 1);
    let bcnt = 0;
    for (let s = 0; s < stateCount; s++) if (accept[s]) bwdList[lastBase + bcnt++] = s;
    bwdCount[n] = bcnt;
    for (let i = n - 1; i >= 0; i--) {
      const cell = line[i];
      const base = i * stateCount;
      const nb = base + stateCount;
      mark.fill(0);
      let cnt = 0;
      for (let a = 0; a < bwdCount[i + 1]; a++) {
        const t = bwdList[nb + a];
        if (cell !== FILLED) {
          for (const s of revE[t]) if (!mark[s]) { mark[s] = 1; bwdList[base + cnt++] = s; }
        }
        if (cell !== EMPTY) {
          for (const s of revF[t]) if (!mark[s]) { mark[s] = 1; bwdList[base + cnt++] = s; }
        }
      }
      bwdCount[i] = cnt;
    }
    const result = new Int8Array(n);
    for (let i = 0; i < n; i++) {
      if (line[i] !== UNKNOWN) {
        result[i] = line[i];
        continue;
      }
      const nb = (i + 1) * stateCount;
      mark.fill(0);
      for (let a = 0; a < bwdCount[i + 1]; a++) mark[bwdList[nb + a]] = 1;
      let canFill = false;
      let canEmpty = false;
      const base = i * stateCount;
      for (let a = 0; a < fwdCount[i]; a++) {
        const s = fwdList[base + a];
        if (!canEmpty) {
          const t = transE[s];
          if (t >= 0 && mark[t]) canEmpty = true;
        }
        if (!canFill) {
          const t = transF[s];
          if (t >= 0 && mark[t]) canFill = true;
        }
        if (canFill && canEmpty) break;
      }
      if (!canFill && !canEmpty) {
        cache.set(key, { ok: false, out: null });
        return false;
      }
      result[i] = canFill && canEmpty ? UNKNOWN : canFill ? FILLED : EMPTY;
    }
    if (cache.size < 30000) cache.set(key, { ok: true, out: result });
    out.set(result);
    return true;
  }
  const countCache = new Map();
  function count(line, cap) {
    const n = line.length;
    let key = cap + ':';
    for (let i = 0; i < n; i++) key += line[i] + 1;
    const hit = countCache.get(key);
    if (hit !== undefined) return hit;
    let cur = new Float64Array(stateCount);
    cur[0] = 1;
    for (let i = 0; i < n; i++) {
      const next = new Float64Array(stateCount);
      const cell = line[i];
      for (let s = 0; s < stateCount; s++) {
        if (!cur[s]) continue;
        if (cell !== FILLED) {
          const t = transE[s];
          if (t >= 0) next[t] = Math.min(cap + 1, next[t] + cur[s]);
        }
        if (cell !== EMPTY) {
          const t = transF[s];
          if (t >= 0) next[t] = Math.min(cap + 1, next[t] + cur[s]);
        }
      }
      cur = next;
    }
    let total = 0;
    for (let s = 0; s < stateCount; s++) if (accept[s]) total = Math.min(cap + 1, total + cur[s]);
    if (countCache.size < 30000) countCache.set(key, total);
    return total;
  }
  function enumerate(line, cap) {
    const n = line.length;
    const bwd = new Uint8Array((n + 1) * stateCount);
    for (let s = 0; s < stateCount; s++) if (accept[s]) bwd[n * stateCount + s] = 1;
    for (let i = n - 1; i >= 0; i--) {
      const cell = line[i];
      for (let s = 0; s < stateCount; s++) {
        let ok = false;
        if (cell !== FILLED) {
          const t = transE[s];
          if (t >= 0 && bwd[(i + 1) * stateCount + t]) ok = true;
        }
        if (!ok && cell !== EMPTY) {
          const t = transF[s];
          if (t >= 0 && bwd[(i + 1) * stateCount + t]) ok = true;
        }
        if (ok) bwd[i * stateCount + s] = 1;
      }
    }
    const results = [];
    const cur = new Int8Array(n);
    (function gen(i, s) {
      if (results.length >= cap) return;
      if (i === n) {
        if (accept[s]) results.push(Int8Array.from(cur));
        return;
      }
      const cell = line[i];
      if (cell !== EMPTY) {
        const t = transF[s];
        if (t >= 0 && bwd[(i + 1) * stateCount + t]) { cur[i] = FILLED; gen(i + 1, t); }
      }
      if (cell !== FILLED) {
        const t = transE[s];
        if (t >= 0 && bwd[(i + 1) * stateCount + t]) { cur[i] = EMPTY; gen(i + 1, t); }
      }
    })(0, 0);
    return results;
  }
  const margCache = new Map();
  let margFwd = null;
  let margBwd = null;
  function marginals(line) {
    const n = line.length;
    let key = '';
    for (let i = 0; i < n; i++) key += line[i] + 1;
    const hit = margCache.get(key);
    if (hit) return hit;
    const need = (n + 1) * stateCount;
    if (!margFwd || margFwd.length < need) {
      margFwd = new Float64Array(need);
      margBwd = new Float64Array(need);
    } else {
      margFwd.fill(0, 0, need);
      margBwd.fill(0, 0, need);
    }
    const fwd = margFwd;
    const bwd = margBwd;
    fwd[0] = 1;
    for (let i = 0; i < n; i++) {
      const cell = line[i];
      const base = i * stateCount;
      const nb = base + stateCount;
      let sum = 0;
      for (let s = 0; s < stateCount; s++) {
        const v = fwd[base + s];
        if (!v) continue;
        if (cell !== FILLED) {
          const t = transE[s];
          if (t >= 0) { fwd[nb + t] += v; sum += v; }
        }
        if (cell !== EMPTY) {
          const t = transF[s];
          if (t >= 0) { fwd[nb + t] += v; sum += v; }
        }
      }
      if (sum > 0) for (let s = 0; s < stateCount; s++) fwd[nb + s] /= sum;
    }
    for (let s = 0; s < stateCount; s++) if (accept[s]) bwd[n * stateCount + s] = 1;
    for (let i = n - 1; i >= 0; i--) {
      const cell = line[i];
      const base = i * stateCount;
      const nb = base + stateCount;
      let sum = 0;
      for (let s = 0; s < stateCount; s++) {
        let v = 0;
        if (cell !== FILLED) {
          const t = transE[s];
          if (t >= 0) v += bwd[nb + t];
        }
        if (cell !== EMPTY) {
          const t = transF[s];
          if (t >= 0) v += bwd[nb + t];
        }
        bwd[base + s] = v;
        sum += v;
      }
      if (sum > 0) for (let s = 0; s < stateCount; s++) bwd[base + s] /= sum;
    }
    const probs = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      if (line[i] === FILLED) { probs[i] = 1; continue; }
      if (line[i] === EMPTY) { probs[i] = 0; continue; }
      const base = i * stateCount;
      const nb = base + stateCount;
      let wf = 0;
      let we = 0;
      for (let s = 0; s < stateCount; s++) {
        const fv = fwd[base + s];
        if (!fv) continue;
        const tf = transF[s];
        if (tf >= 0) wf += fv * bwd[nb + tf];
        const te = transE[s];
        if (te >= 0) we += fv * bwd[nb + te];
      }
      probs[i] = wf + we > 0 ? wf / (wf + we) : 0.5;
    }
    if (margCache.size < 30000) margCache.set(key, probs);
    return probs;
  }
  // Minimum flips of free cells needed for this line to satisfy the clue,
  // given fixed cells (fixedLine) and the current assignment (assignLine).
  const costCache = new Map();
  const costCur = new Float64Array(stateCount);
  const costNext = new Float64Array(stateCount);
  const costStamp = new Int32Array(stateCount);
  let costGen = 0;
  function lineCost(fixedLine, assignLine) {
    const n = fixedLine.length;
    let key = '';
    for (let i = 0; i < n; i++) key += (fixedLine[i] + 1) * 3 + (assignLine[i] + 1);
    const hit = costCache.get(key);
    if (hit !== undefined) return hit;
    const INF = 1e9;
    let active = [0];
    costCur[0] = 0;
    costGen++;
    costStamp[0] = costGen;
    for (let i = 0; i < n; i++) {
      const fixed = fixedLine[i];
      const nextActive = [];
      costGen++;
      const gen = costGen;
      for (const s of active) {
        const base = costCur[s];
        if (fixed !== FILLED) {
          const t = transE[s];
          if (t >= 0) {
            const c = base + (fixed === EMPTY || assignLine[i] === EMPTY ? 0 : 1);
            if (costStamp[t] !== gen || c < costNext[t]) {
              if (costStamp[t] !== gen) nextActive.push(t);
              costStamp[t] = gen;
              costNext[t] = c;
            }
          }
        }
        if (fixed !== EMPTY) {
          const t = transF[s];
          if (t >= 0) {
            const c = base + (fixed === FILLED || assignLine[i] === FILLED ? 0 : 1);
            if (costStamp[t] !== gen || c < costNext[t]) {
              if (costStamp[t] !== gen) nextActive.push(t);
              costStamp[t] = gen;
              costNext[t] = c;
            }
          }
        }
      }
      for (const t of nextActive) costCur[t] = costNext[t];
      active = nextActive;
      if (active.length === 0) break;
    }
    let best = INF;
    for (const s of active) if (accept[s] && costCur[s] < best) best = costCur[s];
    if (costCache.size < 60000) costCache.set(key, best);
    return best;
  }
  // Fast heuristic line cost: edit distance between the assignment's run
  // lengths and the clue (0 exactly when the line satisfies the clue).
  const runScratch = new Int32Array(256);
  const dpPrev = new Float64Array(256);
  const dpCur = new Float64Array(256);
  function runCost(assignLine) {
    let m = 0;
    let c = 0;
    for (let i = 0; i < assignLine.length; i++) {
      if (assignLine[i] === FILLED) c++;
      else if (c > 0) { runScratch[m++] = c; c = 0; }
    }
    if (c > 0) runScratch[m++] = c;
    const k2 = clue.length;
    dpPrev[0] = 0;
    for (let j = 1; j <= k2; j++) dpPrev[j] = dpPrev[j - 1] + clue[j - 1] + 1;
    for (let i = 1; i <= m; i++) {
      dpCur[0] = dpPrev[0] + runScratch[i - 1] + 1;
      for (let j = 1; j <= k2; j++) {
        dpCur[j] = Math.min(
          dpPrev[j - 1] + Math.abs(runScratch[i - 1] - clue[j - 1]),
          dpPrev[j] + runScratch[i - 1] + 1,
          dpCur[j - 1] + clue[j - 1] + 1,
        );
      }
      for (let j = 0; j <= k2; j++) dpPrev[j] = dpCur[j];
    }
    return dpPrev[k2];
  }
  // Placement of this line minimizing flips from assignLine (fixed cells
  // respected). Writes the placement into out.
  function bestPlacement(fixedLine, assignLine, out) {
    const n = fixedLine.length;
    const INF = 1e9;
    const fwd = new Float64Array((n + 1) * stateCount).fill(INF);
    fwd[0] = 0;
    for (let i = 0; i < n; i++) {
      const fixed = fixedLine[i];
      const base = i * stateCount;
      const nb = base + stateCount;
      for (let s = 0; s < stateCount; s++) {
        const v = fwd[base + s];
        if (v >= INF) continue;
        if (fixed !== FILLED) {
          const t = transE[s];
          if (t >= 0) {
            const c = v + (fixed === EMPTY || assignLine[i] === EMPTY ? 0 : 1);
            if (c < fwd[nb + t]) fwd[nb + t] = c;
          }
        }
        if (fixed !== EMPTY) {
          const t = transF[s];
          if (t >= 0) {
            const c = v + (fixed === FILLED || assignLine[i] === FILLED ? 0 : 1);
            if (c < fwd[nb + t]) fwd[nb + t] = c;
          }
        }
      }
    }
    let state = -1;
    let best = INF;
    for (let s = 0; s < stateCount; s++) {
      if (accept[s] && fwd[n * stateCount + s] < best) { best = fwd[n * stateCount + s]; state = s; }
    }
    if (state < 0) return false;
    for (let i = n - 1; i >= 0; i--) {
      const fixed = fixedLine[i];
      const base = i * stateCount;
      let placed = false;
      if (fixed !== EMPTY) {
        for (const s of revF[state]) {
          const c = fwd[base + s] + (fixed === FILLED || assignLine[i] === FILLED ? 0 : 1);
          if (c === fwd[(i + 1) * stateCount + state]) { out[i] = FILLED; state = s; placed = true; break; }
        }
      }
      if (!placed && fixed !== FILLED) {
        for (const s of revE[state]) {
          const c = fwd[base + s] + (fixed === EMPTY || assignLine[i] === EMPTY ? 0 : 1);
          if (c === fwd[(i + 1) * stateCount + state]) { out[i] = EMPTY; state = s; placed = true; break; }
        }
      }
      if (!placed) return false;
    }
    return true;
  }
  return { solve, count, enumerate, marginals, lineCost, runCost, bestPlacement };
}

// Propagate line solving to a fixed point. Mutates `grid`.
// seedRows/seedCols optionally restrict the first dirty lines (used when the
// grid was already at a fixed point and only a few cells changed).
// Returns false on contradiction.
function propagate(grid, W, H, rowSolvers, colSolvers, budget, seedRows, seedCols) {
  const rowInQ = new Uint8Array(H);
  const colInQ = new Uint8Array(W);
  const rowQ = [];
  const colQ = [];
  const pushRow = (y) => { if (!rowInQ[y]) { rowInQ[y] = 1; rowQ.push(y); } };
  const pushCol = (x) => { if (!colInQ[x]) { colInQ[x] = 1; colQ.push(x); } };
  if (seedRows) for (const y of seedRows) pushRow(y);
  else for (let y = 0; y < H; y++) pushRow(y);
  if (seedCols) for (const x of seedCols) pushCol(x);
  else for (let x = 0; x < W; x++) pushCol(x);
  const line = new Int8Array(Math.max(W, H));
  const out = new Int8Array(Math.max(W, H));
  let ri = 0;
  let ci = 0;
  while (ri < rowQ.length || ci < colQ.length) {
    while (ri < rowQ.length) {
      const y = rowQ[ri++];
      rowInQ[y] = 0;
      if (budget) budget.lines++;
      for (let x = 0; x < W; x++) line[x] = grid[y * W + x];
      if (!rowSolvers[y].solve(line.subarray(0, W), out)) return false;
      for (let x = 0; x < W; x++) {
        if (out[x] !== UNKNOWN && grid[y * W + x] === UNKNOWN) {
          grid[y * W + x] = out[x];
          pushCol(x);
        }
      }
    }
    while (ci < colQ.length) {
      const x = colQ[ci++];
      colInQ[x] = 0;
      if (budget) budget.lines++;
      for (let y = 0; y < H; y++) line[y] = grid[y * W + x];
      if (!colSolvers[x].solve(line.subarray(0, H), out)) return false;
      for (let y = 0; y < H; y++) {
        if (out[y] !== UNKNOWN && grid[y * W + x] === UNKNOWN) {
          grid[y * W + x] = out[y];
          pushRow(y);
        }
      }
    }
  }
  return true;
}

function countUnknown(grid) {
  let c = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) c++;
  return c;
}

// One probing round: for every unknown cell, test both values with
// propagation only. A value that contradicts forces the other; cells forced
// the same way in both branches are also learned. Mutates `grid`.
// Returns false on contradiction, true otherwise (possibly with new cells).
function probe(grid, W, H, rowSolvers, colSolvers, budget, onlyCells) {
  const rowU = new Int32Array(H);
  const colU = new Int32Array(W);
  const unknowns = [];
  const allowed = onlyCells ? new Set(onlyCells) : null;
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++)
      if (grid[y * W + x] === UNKNOWN) {
        rowU[y]++; colU[x]++;
        if (!allowed || allowed.has(y * W + x)) unknowns.push(y * W + x);
      }
  unknowns.sort((a, b) => {
    const sa = rowU[(a / W) | 0] + colU[a % W];
    const sb = rowU[(b / W) | 0] + colU[b % W];
    return sa - sb || a - b;
  });
  const learned = new Int8Array(grid.length);
  for (const idx of unknowns) {
    if (budget.probes >= budget.probeLimit) break;
    budget.probes++;
    const y = (idx / W) | 0;
    const x = idx % W;
    const gFill = Int8Array.from(grid);
    gFill[idx] = FILLED;
    const okFill = propagate(gFill, W, H, rowSolvers, colSolvers, budget, [y], [x]);
    const gEmpty = Int8Array.from(grid);
    gEmpty[idx] = EMPTY;
    const okEmpty = propagate(gEmpty, W, H, rowSolvers, colSolvers, budget, [y], [x]);
    if (!okFill && !okEmpty) return false;
    if (!okFill) learned[idx] = EMPTY;
    else if (!okEmpty) learned[idx] = FILLED;
    else {
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && gFill[i] !== UNKNOWN && gFill[i] === gEmpty[i]) {
          learned[i] = gFill[i];
        }
      }
    }
  }
  const seedRows = [];
  const seedCols = [];
  let changed = false;
  for (let i = 0; i < grid.length; i++) {
    if (learned[i] !== UNKNOWN && grid[i] === UNKNOWN) {
      grid[i] = learned[i];
      seedRows.push((i / W) | 0);
      seedCols.push(i % W);
      changed = true;
    }
  }
  if (changed) return propagate(grid, W, H, rowSolvers, colSolvers, budget, seedRows, seedCols);
  return true;
}

// Pick a branching cell: the unknown cell whose row and column together
// hold the fewest other unknowns (most constrained), ties by index.
function pickCell(grid, W, H) {
  const rowU = new Int32Array(H);
  const colU = new Int32Array(W);
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++)
      if (grid[y * W + x] === UNKNOWN) { rowU[y]++; colU[x]++; }
  let best = -1;
  let bestScore = Infinity;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] !== UNKNOWN) continue;
      const score = rowU[y] + colU[x];
      if (score < bestScore) { bestScore = score; best = y * W + x; }
    }
  }
  return best;
}

// Alternating projections: repeatedly replace every row, then every column,
// by the placement closest to the current assignment. Seeded restarts and
// perturbations escape local optima. Returns a solved grid or the best
// assignment found (used to guide the exact search).
function localSearch(grid, W, H, rowSolvers, colSolvers, sweepBudget) {
  let seed = 2166136261;
  for (let i = 0; i < grid.length; i++) seed = Math.imul(seed ^ (grid[i] + 2), 16777619);
  let rngState = seed >>> 0;
  const rand = () => {
    rngState = (Math.imul(rngState, 1664525) + 1013904223) >>> 0;
    return rngState / 4294967296;
  };
  const fixedLine = new Int8Array(Math.max(W, H));
  const assignLine = new Int8Array(Math.max(W, H));
  const placedLine = new Int8Array(Math.max(W, H));
  const totalCost = (assign) => {
    let total = 0;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) assignLine[x] = assign[y * W + x];
      total += rowSolvers[y].runCost(assignLine.subarray(0, W));
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) assignLine[y] = assign[y * W + x];
      total += colSolvers[x].runCost(assignLine.subarray(0, H));
    }
    return total;
  };
  const initAssign = () => {
    const assign = new Int8Array(W * H);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) fixedLine[x] = grid[y * W + x];
      const marg = rowSolvers[y].marginals(fixedLine.subarray(0, W));
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        assign[i] = grid[i] !== UNKNOWN ? grid[i] : rand() < marg[x] ? FILLED : EMPTY;
      }
    }
    return assign;
  };
  let bestAssign = null;
  let bestCost = Infinity;
  let sweeps = 0;
  while (sweeps < sweepBudget) {
    const assign = initAssign();
    let cost = totalCost(assign);
    let stuck = 0;
    while (sweeps < sweepBudget && cost > 0 && stuck < 25) {
      sweeps++;
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) { fixedLine[x] = grid[y * W + x]; assignLine[x] = assign[y * W + x]; }
        if (rowSolvers[y].bestPlacement(fixedLine.subarray(0, W), assignLine.subarray(0, W), placedLine)) {
          for (let x = 0; x < W; x++) assign[y * W + x] = placedLine[x];
        }
      }
      for (let x = 0; x < W; x++) {
        for (let y = 0; y < H; y++) { fixedLine[y] = grid[y * W + x]; assignLine[y] = assign[y * W + x]; }
        if (colSolvers[x].bestPlacement(fixedLine.subarray(0, H), assignLine.subarray(0, H), placedLine)) {
          for (let y = 0; y < H; y++) assign[y * W + x] = placedLine[y];
        }
      }
      const newCost = totalCost(assign);
      if (newCost < cost) { cost = newCost; stuck = 0; } else {
        stuck++;
        // Perturb: flip a few random free cells.
        const flips = 3 + ((rand() * 12) | 0);
        for (let f = 0; f < flips; f++) {
          const i = (rand() * grid.length) | 0;
          if (grid[i] === UNKNOWN) assign[i] = -assign[i];
        }
        cost = totalCost(assign);
      }
      if (cost < bestCost) {
        bestCost = cost;
        bestAssign = Int8Array.from(assign);
        if (cost === 0) break;
      }
    }
    if (bestCost === 0) break;
  }
  return { solved: bestCost === 0 ? bestAssign : null, best: bestAssign, bestCost };
}

// Deterministic min-conflicts local search over the free cells. Cost of a
// line is the minimum flips needed to satisfy its clue; the search flips
// cells in violated lines, with seeded restarts. Returns a solved grid, or
// the best assignment found (used to guide the exact search).
function localSearchMinConflicts(grid, W, H, rowSolvers, colSolvers, flipBudget) {
  let seed = 2166136261;
  for (let i = 0; i < grid.length; i++) seed = Math.imul(seed ^ (grid[i] + 2), 16777619);
  let rngState = seed >>> 0;
  const rand = () => {
    rngState = (Math.imul(rngState, 1664525) + 1013904223) >>> 0;
    return rngState / 4294967296;
  };
  const fixedRow = new Int8Array(W);
  const assignRow = new Int8Array(W);
  const fixedCol = new Int8Array(H);
  const assignCol = new Int8Array(H);
  const rowCostOf = (assign, y) => {
    for (let x = 0; x < W; x++) assignRow[x] = assign[y * W + x];
    return rowSolvers[y].runCost(assignRow);
  };
  const colCostOf = (assign, x) => {
    for (let y = 0; y < H; y++) assignCol[y] = assign[y * W + x];
    return colSolvers[x].runCost(assignCol);
  };
  const initAssign = () => {
    const assign = new Int8Array(W * H);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) fixedRow[x] = grid[y * W + x];
      const marg = rowSolvers[y].marginals(fixedRow);
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        assign[i] = grid[i] !== UNKNOWN ? grid[i] : rand() < marg[x] ? FILLED : EMPTY;
      }
    }
    return assign;
  };
  let bestAssign = null;
  let bestCost = Infinity;
  let flips = 0;
  while (flips < flipBudget) {
    const assign = initAssign();
    const rowCost = new Float64Array(H);
    const colCost = new Float64Array(W);
    let total = 0;
    for (let y = 0; y < H; y++) { rowCost[y] = rowCostOf(assign, y); total += rowCost[y]; }
    for (let x = 0; x < W; x++) { colCost[x] = colCostOf(assign, x); total += colCost[x]; }
    let sinceImprove = 0;
    while (flips < flipBudget && total > 0 && sinceImprove < 6000) {
      flips++;
      sinceImprove++;
      // Pick a violated line by scanning from a random offset.
      let pick = -1;
      const startAt = (rand() * (W + H)) | 0;
      for (let t = 0; t < W + H; t++) {
        const idx = (startAt + t) % (W + H);
        if (idx < H ? rowCost[idx] > 0 : colCost[idx - H] > 0) { pick = idx; break; }
      }
      if (pick < 0) break;
      const cellsInLine = [];
      if (pick < H) {
        for (let x = 0; x < W; x++) if (grid[pick * W + x] === UNKNOWN) cellsInLine.push(pick * W + x);
      } else {
        const x = pick - H;
        for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) cellsInLine.push(y * W + x);
      }
      if (cellsInLine.length === 0) break;
      let chosen = cellsInLine[(rand() * cellsInLine.length) | 0];
      if (rand() >= 0.04) {
        // Evaluate a bounded candidate subset to keep flips cheap.
        const cands = cellsInLine.length <= 12 ? cellsInLine : [...cellsInLine].sort(() => rand() - 0.5).slice(0, 12);
        let bestDelta = Infinity;
        for (const i of cands) {
          const y = (i / W) | 0;
          const x = i % W;
          assign[i] = -assign[i];
          const delta = rowCostOf(assign, y) + colCostOf(assign, x) - rowCost[y] - colCost[x];
          assign[i] = -assign[i];
          if (delta < bestDelta || (delta === bestDelta && rand() < 0.5)) {
            bestDelta = delta;
            chosen = i;
          }
        }
      }
      const cy = (chosen / W) | 0;
      const cx = chosen % W;
      assign[chosen] = -assign[chosen];
      const nr = rowCostOf(assign, cy);
      const nc = colCostOf(assign, cx);
      total += nr + nc - rowCost[cy] - colCost[cx];
      rowCost[cy] = nr;
      colCost[cx] = nc;
      if (total < bestCost) {
        bestCost = total;
        bestAssign = Int8Array.from(assign);
        sinceImprove = 0;
        if (total === 0) break;
      }
    }
    if (bestCost === 0) break;
  }
  return { solved: bestCost === 0 ? bestAssign : null, best: bestAssign, bestCost };
}

// Split unknown cells into independent components: rows and columns are
// graph nodes, an unknown cell joins its row and column. Components share
// no line, so each can be searched on its own.
function components(grid, W, H) {
  const parent = new Int32Array(W + H);
  for (let i = 0; i < W + H; i++) parent[i] = i;
  const find = (a) => {
    let r = a;
    while (parent[r] !== r) r = parent[r];
    while (parent[a] !== r) { const t = parent[a]; parent[a] = r; a = t; }
    return r;
  };
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++)
      if (grid[y * W + x] === UNKNOWN) {
        const ra = find(y);
        const rb = find(H + x);
        if (ra !== rb) parent[ra] = rb;
      }
  const byRoot = new Map();
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++)
      if (grid[y * W + x] === UNKNOWN) {
        const r = find(y);
        if (!byRoot.has(r)) byRoot.set(r, []);
        byRoot.get(r).push(y * W + x);
      }
  return [...byRoot.values()].sort((a, b) => a.length - b.length);
}

function solveComponent(grid, W, H, rowSolvers, colSolvers, budget, cells, seedRow, seedCol, depth, guide) {
  if (budget.nodes >= budget.nodeLimit) return null;
  budget.nodes++;
  const seeds = seedRow < 0 ? [undefined, undefined] : [[seedRow], [seedCol]];
  if (!propagate(grid, W, H, rowSolvers, colSolvers, budget, seeds[0], seeds[1])) return null;
  let remaining = cells.filter((i) => grid[i] === UNKNOWN);
  if (remaining.length === 0) return grid;
  if (remaining.length <= 400) {
    if (!probe(grid, W, H, rowSolvers, colSolvers, budget, remaining)) return null;
    remaining = cells.filter((i) => grid[i] === UNKNOWN);
    if (remaining.length === 0) return grid;
  }
  // Branch on the most confident unknown cell of the most constrained line.
  const rowU = new Int32Array(H);
  const colU = new Int32Array(W);
  for (const i of remaining) { rowU[(i / W) | 0]++; colU[i % W]++; }
  const lineBuf = new Int8Array(Math.max(W, H));
  let bestLineU = Infinity;
  let bestIsRow = true;
  let bestIdx = -1;
  for (let y = 0; y < H; y++) if (rowU[y] > 0 && rowU[y] < bestLineU) { bestLineU = rowU[y]; bestIsRow = true; bestIdx = y; }
  for (let x = 0; x < W; x++) if (colU[x] > 0 && colU[x] < bestLineU) { bestLineU = colU[x]; bestIsRow = false; bestIdx = x; }
  let cell = remaining[0];
  let bestVal = FILLED;
  if (bestIsRow) {
    for (let x = 0; x < W; x++) lineBuf[x] = grid[bestIdx * W + x];
    const marg = rowSolvers[bestIdx].marginals(lineBuf.subarray(0, W));
    let bestScore = -1;
    for (let x = 0; x < W; x++) {
      if (grid[bestIdx * W + x] !== UNKNOWN) continue;
      const p = Math.min(0.999999, Math.max(0.000001, marg[x]));
      const s = Math.abs(Math.log(p / (1 - p)));
      if (s > bestScore) { bestScore = s; cell = bestIdx * W + x; bestVal = p >= 0.5 ? FILLED : EMPTY; }
    }
  } else {
    for (let y = 0; y < H; y++) lineBuf[y] = grid[y * W + bestIdx];
    const marg = colSolvers[bestIdx].marginals(lineBuf.subarray(0, H));
    let bestScore = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + bestIdx] !== UNKNOWN) continue;
      const p = Math.min(0.999999, Math.max(0.000001, marg[y]));
      const s = Math.abs(Math.log(p / (1 - p)));
      if (s > bestScore) { bestScore = s; cell = y * W + bestIdx; bestVal = p >= 0.5 ? FILLED : EMPTY; }
    }
  }
  const cy = (cell / W) | 0;
  const cx = cell % W;
  for (const v of [bestVal, -bestVal]) {
    const next = Int8Array.from(grid);
    next[cell] = v;
    const found = solveComponent(next, W, H, rowSolvers, colSolvers, budget, cells, cy, cx, depth + 1, guide);
    if (found) return found;
    if (budget.nodes >= budget.nodeLimit) return null;
  }
  return null;
}

// Weighted line solver for belief propagation: given per-cell log-odds
// weights coming from the perpendicular factor, posterior() returns this
// line's log-odds contribution for every cell (its own message).
function makeWeighted(clue) {
  const k = clue.length;
  let maxBlock = 0;
  for (const b of clue) if (b > maxBlock) maxBlock = b;
  const stride = maxBlock + 1;
  const stateCount = (k + 1) * stride;
  const transE = new Int32Array(stateCount).fill(-1);
  const transF = new Int32Array(stateCount).fill(-1);
  const accept = new Uint8Array(stateCount);
  for (let j = 0; j <= k; j++) {
    for (let r = 0; r <= maxBlock; r++) {
      const s = j * stride + r;
      if (r === 0) transE[s] = s;
      else if (j < k && r === clue[j]) transE[s] = (j + 1) * stride;
      if (j < k && r < clue[j]) transF[s] = j * stride + r + 1;
      if (j === k ? r === 0 : j === k - 1 && r === clue[j]) accept[s] = 1;
    }
  }
  let fwd = null;
  let bwd = null;
  function posterior(fixed, logOddsIn) {
    const n = fixed.length;
    const need = (n + 1) * stateCount;
    if (!fwd || fwd.length < need) {
      fwd = new Float64Array(need);
      bwd = new Float64Array(need);
    } else {
      fwd.fill(0, 0, need);
      bwd.fill(0, 0, need);
    }
    fwd[0] = 1;
    for (let i = 0; i < n; i++) {
      const wF = fixed[i] === EMPTY ? 0 : Math.exp(Math.min(30, Math.max(-30, logOddsIn[i])));
      const wE = fixed[i] === FILLED ? 0 : 1;
      const base = i * stateCount;
      const nb = base + stateCount;
      let sum = 0;
      for (let s = 0; s < stateCount; s++) {
        const v = fwd[base + s];
        if (!v) continue;
        const te = transE[s];
        if (te >= 0) { fwd[nb + te] += v * wE; sum += v * wE; }
        const tf = transF[s];
        if (tf >= 0) { fwd[nb + tf] += v * wF; sum += v * wF; }
      }
      if (sum > 0) for (let s = 0; s < stateCount; s++) fwd[nb + s] /= sum;
    }
    for (let s = 0; s < stateCount; s++) if (accept[s]) bwd[n * stateCount + s] = 1;
    for (let i = n - 1; i >= 0; i--) {
      const wF = fixed[i] === EMPTY ? 0 : Math.exp(Math.min(30, Math.max(-30, logOddsIn[i])));
      const wE = fixed[i] === FILLED ? 0 : 1;
      const base = i * stateCount;
      const nb = base + stateCount;
      let sum = 0;
      for (let s = 0; s < stateCount; s++) {
        let v = 0;
        const te = transE[s];
        if (te >= 0) v += wE * bwd[nb + te];
        const tf = transF[s];
        if (tf >= 0) v += wF * bwd[nb + tf];
        bwd[base + s] = v;
        sum += v;
      }
      if (sum > 0) for (let s = 0; s < stateCount; s++) bwd[base + s] /= sum;
    }
    const out = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const base = i * stateCount;
      const nb = base + stateCount;
      let wf = 0;
      let we = 0;
      for (let s = 0; s < stateCount; s++) {
        const fv = fwd[base + s];
        if (!fv) continue;
        const tf = transF[s];
        if (tf >= 0) wf += fv * bwd[nb + tf];
        const te = transE[s];
        if (te >= 0) we += fv * bwd[nb + te];
      }
      out[i] = Math.log(Math.max(1e-12, wf) / Math.max(1e-12, we));
    }
    return out;
  }
  return { posterior };
}

// Belief propagation over the row/column factor graph. Returns per-cell
// beliefs (summed row+column log-odds messages) for the current grid.
// Deterministic: fixed iteration count cap, damped updates, no clock.
function bpBeliefs(W, H, rowClues, colClues, grid, maxIters, damp = 0.5) {
  const rowW = rowClues.map(makeWeighted);
  const colW = colClues.map(makeWeighted);
  const msgR = new Float64Array(W * H);
  const msgC = new Float64Array(W * H);
  const fixedLine = new Int8Array(Math.max(W, H));
  const inLine = new Float64Array(Math.max(W, H));
  for (let it = 0; it < maxIters; it++) {
    let maxDelta = 0;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) { fixedLine[x] = grid[y * W + x]; inLine[x] = msgC[y * W + x]; }
      const post = rowW[y].posterior(fixedLine.subarray(0, W), inLine.subarray(0, W));
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        const nv = msgR[i] * (1 - damp) + post[x] * damp;
        const d = Math.abs(nv - msgR[i]);
        if (d > maxDelta) maxDelta = d;
        msgR[i] = nv;
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) { fixedLine[y] = grid[y * W + x]; inLine[y] = msgR[y * W + x]; }
      const post = colW[x].posterior(fixedLine.subarray(0, H), inLine.subarray(0, H));
      for (let y = 0; y < H; y++) {
        const i = y * W + x;
        const nv = msgC[i] * (1 - damp) + post[y] * damp;
        const d = Math.abs(nv - msgC[i]);
        if (d > maxDelta) maxDelta = d;
        msgC[i] = nv;
      }
    }
    if (maxDelta < 0.01) break;
  }
  const belief = new Float64Array(W * H);
  for (let i = 0; i < W * H; i++) belief[i] = msgR[i] + msgC[i];
  return belief;
}

// Exact search guided by BP beliefs: branch on the unknown cell with the
// strongest belief, try its believed value first, propagate exactly.
// Backtracking corrects the cells BP got wrong.
function guidedSearch(grid, W, H, rowSolvers, colSolvers, budget, belief, seedRow, seedCol) {
  if (budget.nodes >= budget.nodeLimit) return null;
  budget.nodes++;
  const seeds = seedRow < 0 ? [undefined, undefined] : [[seedRow], [seedCol]];
  if (!propagate(grid, W, H, rowSolvers, colSolvers, budget, seeds[0], seeds[1])) return null;
  if (countUnknown(grid) === 0) return grid;
  let cell = -1;
  let best = -1;
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== UNKNOWN) continue;
    const s = Math.abs(belief[i]);
    if (s > best) { best = s; cell = i; }
  }
  const v = belief[cell] >= 0 ? FILLED : EMPTY;
  const cy = (cell / W) | 0;
  const cx = cell % W;
  for (const val of [v, -v]) {
    const next = Int8Array.from(grid);
    next[cell] = val;
    const found = guidedSearch(next, W, H, rowSolvers, colSolvers, budget, belief, cy, cx);
    if (found) return found;
    if (budget.nodes >= budget.nodeLimit) return null;
  }
  return null;
}

// Shared deterministic work budget across the whole set: search nodes are
// counted, never timed, so both executions spend identically.
const totalWork = { nodes: 0, nodeCap: 900000 };

function solvePuzzle(W, H, rowClues, colClues) {
  const side = Math.max(W, H);
  const budget = {
    lines: 0,
    probes: 0,
    nodes: 0,
    probeLimit: side <= 30 ? 6000 : side <= 50 ? 5000 : 4000,
    nodeLimit: side <= 30 ? 60000 : side <= 50 ? 80000 : 25000,
  };
  const rowSolvers = rowClues.map(makeLineSolver);
  const colSolvers = colClues.map(makeLineSolver);
  let grid = new Int8Array(W * H);
  let ok = propagate(grid, W, H, rowSolvers, colSolvers, budget);
  if (ok && countUnknown(grid) > 0) {
    // Primary path: BP beliefs guide an exact backtracking search. On
    // near-random grids line solving alone determines almost nothing, but
    // BP beliefs point at the planted solution strongly enough that the
    // guided search finishes in a few hundred nodes on most instances.
    const belief = bpBeliefs(W, H, rowClues, colClues, grid, 40);
    const sizeLimit = side <= 30 ? 60000 : side <= 50 ? 250000 : 600000;
    const guidedBudget = {
      lines: 0,
      probes: 0,
      nodes: 0,
      probeLimit: 0,
      nodeLimit: Math.max(0, Math.min(sizeLimit, totalWork.nodeCap - totalWork.nodes)),
    };
    const solved = guidedSearch(Int8Array.from(grid), W, H, rowSolvers, colSolvers, guidedBudget, belief, -1, -1);
    totalWork.nodes += guidedBudget.nodes;
    if (solved) {
      grid = solved;
    } else if (totalWork.nodes < totalWork.nodeCap) {
      // Second guided attempt with differently damped beliefs: BP can
      // settle into a misleading fixed point on some draws, and a second
      // belief set often guides the search past it.
      const belief2 = bpBeliefs(W, H, rowClues, colClues, grid, 60, 0.3);
      const guidedBudget2 = {
        lines: 0,
        probes: 0,
        nodes: 0,
        probeLimit: 0,
        nodeLimit: Math.max(0, Math.min(sizeLimit, totalWork.nodeCap - totalWork.nodes)),
      };
      const solved2 = guidedSearch(Int8Array.from(grid), W, H, rowSolvers, colSolvers, guidedBudget2, belief2, -1, -1);
      totalWork.nodes += guidedBudget2.nodes;
      if (solved2) grid = solved2;
      else runFallback();
    } else {
      runFallback();
    }
    function runFallback() {
      // Fallback: probing, local search and component search, bounded by
      // whatever deterministic work budget remains.
      budget.nodeLimit = Math.max(0, Math.min(budget.nodeLimit, totalWork.nodeCap - totalWork.nodes));
      let before = countUnknown(grid);
      while (before > 0 && budget.probes < budget.probeLimit) {
        if (!probe(grid, W, H, rowSolvers, colSolvers, budget)) { ok = false; break; }
        const after = countUnknown(grid);
        if (after === before) break;
        before = after;
      }
      if (ok && countUnknown(grid) > 0) {
        const flipBudget = side <= 30 ? 400 : side <= 50 ? 300 : 0;
        const ls = flipBudget > 0 ? localSearch(grid, W, H, rowSolvers, colSolvers, flipBudget) : { solved: null, best: null, bestCost: Infinity };
        if (ls.solved) {
          grid = ls.solved;
        } else {
          for (const cells of components(grid, W, H)) {
            const solvedComp = solveComponent(grid, W, H, rowSolvers, colSolvers, budget, cells, -1, -1, 0, ls.best);
            if (!solvedComp) { ok = false; break; }
            grid = solvedComp;
          }
        }
      }
      totalWork.nodes += budget.nodes;
    }
  }
  const found = ok && countUnknown(grid) === 0 ? grid : null;
  const out = found || grid;
  // Always emit a well-formed grid: leftover unknowns (only when the work
  // budget ran out) are written as empty so the instance stays answered.
  const rows = [];
  for (let y = 0; y < H; y++) {
    let row = '';
    for (let x = 0; x < W; x++) row += out[y * W + x] === FILLED ? '#' : '.';
    rows.push(row);
  }
  return rows.join('\n') + '\n';
}

function parsePuzzle(text) {
  const lines = text.trim().split(/\r?\n/);
  const [W, H] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (s) => {
    const parts = s.trim().split(/\s+/).map(Number);
    return parts.length === 1 && parts[0] === 0 ? [] : parts;
  };
  const rowClues = [];
  for (let y = 0; y < H; y++) rowClues.push(clue(lines[1 + y]));
  const colClues = [];
  for (let x = 0; x < W; x++) colClues.push(clue(lines[1 + H + x]));
  return { W, H, rowClues, colClues };
}

const ids = readdirSync('/input').sort();
for (const id of ids) {
  const text = readFileSync(join('/input', id, 'puzzle.txt'), 'utf8');
  const { W, H, rowClues, colClues } = parsePuzzle(text);
  const answer = solvePuzzle(W, H, rowClues, colClues);
  mkdirSync(join('/output', id), { recursive: true });
  writeFileSync(join('/output', id, 'solution.txt'), answer);
}
