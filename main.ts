// Nonogram solver: exact DP line solving to a fixed point, probing (each
// unknown cell tried both ways; a value that contradicts is ruled out, cells
// both trials agree on are kept), then depth-first search branching on the
// most constrained line. Deterministic: fixed iteration order, work counted
// in line solves, never the clock, no randomness, no environment reads beyond
// the two input/output directory env vars the harness defines.
// Node 22, built-ins only. Reads /input/<id>/puzzle.txt (or
// MAKEFUN_INPUT_DIR), writes /output/<id>/solution.txt (or
// MAKEFUN_OUTPUT_DIR) with mode 0644.
import { chmodSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Deterministic work budgets in line solves (counts, not time), shared
// across the set so one hard instance cannot eat the whole run.
const GLOBAL_WORK_BUDGET = 700000;
const PER_INSTANCE_WORK_BUDGET = 400000;
let work = 0;
let exhausted = false;

// Scratch buffers reused by the line DP (single-threaded, non-reentrant):
// allocating fresh typed arrays per line solve dominated the runtime.
const MAXL = 80;
const MAXK = 45;
const _emptyPref = new Int32Array(MAXL + 2);
const _filledPref = new Int32Array(MAXL + 2);
const _fwd = new Uint8Array(MAXK * (MAXL + 2));
const _bwd = new Uint8Array(MAXK * (MAXL + 3));
const _canEmpty = new Uint8Array(MAXL);
const _cover = new Int32Array(MAXL + 2);
const _fwdF = new Float64Array(MAXK * (MAXL + 2));
const _bwdF = new Float64Array(MAXK * (MAXL + 3));

// ---------------------------------------------------------------- line DP
// solveLine(line, clue, out): exact line solve. out[i] is the value forced
// in every placement consistent with the known cells (UNKNOWN if both a
// filled and an empty placement exist). Returns false if no placement fits.
// Forward/backward DP over block placements, with prefix sums so every
// range test (does [a,b) hold a filled / empty cell) is O(1).
function solveLine(line, clue, out) {
  work++;
  const L = line.length;
  const k = clue.length;
  const W = L + 1;
  const emptyPref = _emptyPref;
  const filledPref = _filledPref;
  emptyPref[0] = 0;
  filledPref[0] = 0;
  for (let i = 0; i < L; i++) {
    emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
    filledPref[i + 1] = filledPref[i] + (line[i] === FILLED ? 1 : 0);
  }
  const fwd = _fwd;
  for (let i = 0; i <= L; i++) fwd[i] = filledPref[i] === 0 ? 1 : 0;
  // Scratch reuse: the j>=1 rows' column 0 is never written by the loop
  // below, so zero it explicitly (a stale 1 would invent placements).
  for (let j = 1; j <= k; j++) fwd[j * W] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (line[i - 1] !== FILLED && fwd[base + i - 1]) ok = 1;
      const s = i - len;
      if (!ok && s >= 0 && emptyPref[i] - emptyPref[s] === 0) {
        if (j === 1) ok = filledPref[s] === 0 ? 1 : 0;
        else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1]) ok = 1;
      }
      fwd[base + i] = ok;
    }
  }
  if (!fwd[k * W + L]) return false;
  const W2 = L + 2;
  const bwd = _bwd;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = filledPref[L] - filledPref[i] === 0 ? 1 : 0;
  // Same staleness trap: bwd[j][L] for j<k is never written below.
  for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== FILLED && bwd[base + i + 1]) ok = 1;
      const e = i + len;
      if (!ok && e <= L && emptyPref[e] - emptyPref[i] === 0) {
        if (j === k - 1) ok = filledPref[L] - filledPref[e] === 0 ? 1 : 0;
        else if (e < L && line[e] !== FILLED && bwd[next + e + 1]) ok = 1;
      }
      bwd[base + i] = ok;
    }
  }
  const canEmpty = _canEmpty;
  for (let c = 0; c < L; c++) {
    canEmpty[c] = 0;
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W + c] && bwd[j * W2 + c + 1]) { canEmpty[c] = 1; break; }
    }
  }
  const cover = _cover;
  for (let i = 0; i <= L; i++) cover[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (emptyPref[s + len] - emptyPref[s] !== 0) continue;
      let left;
      if (j === 0) left = filledPref[s] === 0 ? 1 : 0;
      else left = s >= 1 && line[s - 1] !== FILLED && fwd[j * W + s - 1] ? 1 : 0;
      if (!left) continue;
      const e = s + len;
      let right;
      if (j === k - 1) right = filledPref[L] - filledPref[e] === 0 ? 1 : 0;
      else right = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] ? 1 : 0;
      if (!right) continue;
      cover[s]++;
      cover[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += cover[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// Count placements of a line consistent with its known cells, capped at cap.
function countPlacements(line, clue, cap) {
  const L = line.length;
  const k = clue.length;
  const W = L + 1;
  const emptyPref = new Int32Array(W + 1);
  const filledPref = new Int32Array(W + 1);
  for (let i = 0; i < L; i++) {
    emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
    filledPref[i + 1] = filledPref[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyPref[b] - emptyPref[a] === 0;
  const noFilled = (a, b) => filledPref[b] - filledPref[a] === 0;
  const fwd = new Float64Array((k + 1) * W);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    for (let i = 1; i <= L; i++) {
      let v = 0;
      if (line[i - 1] !== FILLED) v += fwd[base + i - 1];
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) { if (noFilled(0, s)) v += 1; }
        else if (s >= 1 && line[s - 1] !== FILLED) v += fwd[prev + s - 1];
      }
      fwd[base + i] = v > cap ? cap : v;
    }
  }
  return fwd[k * W + L];
}

// Enumerate placements (as arrays of FILLED/EMPTY) consistent with known
// cells, in deterministic leftmost-first order, at most cap of them.
function enumPlacements(line, clue, cap) {
  const L = line.length;
  const k = clue.length;
  const out = [];
  const cur = new Int8Array(L).fill(EMPTY);
  function rec(j, pos) {
    if (out.length >= cap) return;
    if (j === k) {
      for (let t = pos; t < L; t++) if (line[t] === FILLED) return;
      out.push(Int8Array.from(cur));
      return;
    }
    const len = clue[j];
    let rest = 0;
    for (let q = j + 1; q < k; q++) rest += clue[q] + 1;
    for (let s = pos; s + len + rest <= L; s++) {
      let bad = 0;
      for (let t = pos; t < s; t++) if (line[t] === FILLED) { bad = 1; break; }
      if (bad) break;
      for (let t = s; t < s + len; t++) if (line[t] === EMPTY) { bad = 1; break; }
      if (bad) continue;
      for (let t = s; t < s + len; t++) cur[t] = FILLED;
      rec(j + 1, s + len + 1);
      for (let t = s; t < s + len; t++) cur[t] = EMPTY;
      if (out.length >= cap) return;
    }
  }
  rec(0, 0);
  return out;
}

// For each cell of a line, the fraction of consistent placements that fill
// it (0..1), from capped DP placement counts. Used to pick a branching cell
// whose split is closest to even.
function fillFractions(line, clue) {
  const L = line.length;
  const k = clue.length;
  const CAP = 1e15;
  const W = L + 1;
  const emptyPref = new Int32Array(W + 1);
  const filledPref = new Int32Array(W + 1);
  for (let i = 0; i < L; i++) {
    emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
    filledPref[i + 1] = filledPref[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyPref[b] - emptyPref[a] === 0;
  const noFilled = (a, b) => filledPref[b] - filledPref[a] === 0;
  const fwd = new Float64Array((k + 1) * W);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let v = 0;
      if (line[i - 1] !== FILLED) v += fwd[j * W + i - 1];
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) { if (noFilled(0, s)) v += 1; }
        else if (s >= 1 && line[s - 1] !== FILLED) v += fwd[(j - 1) * W + s - 1];
      }
      fwd[j * W + i] = v > CAP ? CAP : v;
    }
  }
  const total = fwd[k * W + L];
  const W2 = L + 2;
  const bwd = new Float64Array((k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let v = 0;
      if (line[i] !== FILLED) v += bwd[j * W2 + i + 1];
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        if (j === k - 1) { if (noFilled(e, L)) v += 1; }
        else if (e < L && line[e] !== FILLED) v += bwd[(j + 1) * W2 + e + 1];
      }
      bwd[j * W2 + i] = v > CAP ? CAP : v;
    }
  }
  const frac = new Float64Array(L);
  if (total <= 0) return frac;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      let left;
      if (j === 0) left = noFilled(0, s) ? 1 : 0;
      else left = s >= 1 && line[s - 1] !== FILLED ? fwd[j * W + s - 1] : 0;
      if (!left) continue;
      const e = s + len;
      let right;
      if (j === k - 1) right = noFilled(e, L) ? 1 : 0;
      else right = e < L && line[e] !== FILLED ? bwd[(j + 1) * W2 + e + 1] : 0;
      if (!right) continue;
      const ways = left * right;
      for (let c = s; c < e; c++) frac[c] += ways;
    }
  }
  for (let c = 0; c < L; c++) frac[c] = Math.min(1, frac[c] / total);
  return frac;
}

// ------------------------------------------------------------- propagation
function lineClueMatches(cells, clue) {
  const got = [];
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) { got.push(run); run = 0; }
  }
  if (run > 0) got.push(run);
  if (got.length !== clue.length) return false;
  for (let i = 0; i < got.length; i++) if (got[i] !== clue[i]) return false;
  return true;
}

// Propagate line solving to a fixed point, in place. dirtyRows/dirtyCols
// optionally limit the first pass to those lines (a trial starts from one
// changed cell). Returns 'solved' | 'stuck' | 'contradiction'.
function propagate(grid, W, H, rows, cols, dirtyRows, dirtyCols) {
  const rowDirty = dirtyRows || new Uint8Array(H).fill(1);
  const colDirty = dirtyCols || new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) { rowBuf[x] = grid[y * W + x]; if (rowBuf[x] === UNKNOWN) unk++; }
      if (unk === 0) continue;
      if (!solveLine(rowBuf, rows[y], rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) { grid[y * W + x] = rowOut[x]; colDirty[x] = 1; more = true; }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) { colBuf[y] = grid[y * W + x]; if (colBuf[y] === UNKNOWN) unk++; }
      if (unk === 0) continue;
      if (!solveLine(colBuf, cols[x], colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) { grid[y * W + x] = colOut[y]; rowDirty[y] = 1; more = true; }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  for (let y = 0; y < H; y++) {
    if (!lineClueMatches(grid.subarray(y * W, (y + 1) * W), rows[y])) return 'contradiction';
  }
  for (let x = 0; x < W; x++) {
    const col = new Int8Array(H);
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!lineClueMatches(col, cols[x])) return 'contradiction';
  }
  return 'solved';
}

// One trial: set cell to value on a copy and propagate from its row/col.
function trial(grid, W, H, rows, cols, cell, value) {
  const g = grid.slice();
  g[cell] = value;
  const dr = new Uint8Array(H);
  const dc = new Uint8Array(W);
  dr[(cell / W) | 0] = 1;
  dc[cell % W] = 1;
  const st = propagate(g, W, H, rows, cols, dr, dc);
  return { grid: g, status: st };
}

// Probing, in place: line solving, then every unknown cell tried both ways.
// A value that contradicts is ruled out (the other trial's grid is kept);
// cells both trials agree on are set. Repeats until a full pass moves
// nothing. Returns 'solved' | 'stuck' | 'contradiction'. Sets `exhausted`
// and returns 'stuck' when a work budget runs out.
function probe(grid, W, H, rows, cols, workLimit) {
  let st = propagate(grid, W, H, rows, cols);
  if (st !== 'stuck') return st;
  for (let moved = true; moved;) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (work >= workLimit) { exhausted = true; return 'stuck'; }
      const a = trial(grid, W, H, rows, cols, cell, FILLED);
      if (a.status === 'solved') { grid.set(a.grid); return 'solved'; }
      if (work >= workLimit) { exhausted = true; return 'stuck'; }
      const b = trial(grid, W, H, rows, cols, cell, EMPTY);
      if (b.status === 'solved') { grid.set(b.grid); return 'solved'; }
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      if (a.status === 'contradiction') { grid.set(b.grid); moved = true; continue; }
      if (b.status === 'contradiction') { grid.set(a.grid); moved = true; continue; }
      let changed = false;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
          grid[i] = a.grid[i];
          changed = true;
        }
      }
      if (changed) {
        moved = true;
        st = propagate(grid, W, H, rows, cols);
        if (st !== 'stuck') return st;
      }
      if (work >= workLimit) { exhausted = true; return 'stuck'; }
    }
  }
  return 'stuck';
}

// Line probing: for a line with few consistent placements, try each
// placement (propagating from it) and keep only the survivors. Cells equal
// in every survivor are forced. Sound: any solution's line equals one
// surviving placement, and propagation from a placement only sets cells
// every extension of it must have. Returns 'solved' | 'stuck' |
// 'contradiction', or 'changed' when it forced cells (caller re-propagates).
const LINE_PROBE_CAP = 64;
function lineProbeOne(grid, W, H, rows, cols, isRow, idx) {
  const clue = isRow ? rows[idx] : cols[idx];
  const L = isRow ? W : H;
  const line = new Int8Array(L);
  if (isRow) {
    for (let x = 0; x < W; x++) line[x] = grid[idx * W + x];
  } else {
    for (let y = 0; y < H; y++) line[y] = grid[y * W + idx];
  }
  let unk = 0;
  for (let i = 0; i < L; i++) if (line[i] === UNKNOWN) unk++;
  if (unk === 0) return 'stuck';
  const n = countPlacements(line, clue, LINE_PROBE_CAP + 1);
  if (n <= 1 || n > LINE_PROBE_CAP) return 'stuck';
  const placements = enumPlacements(line, clue, LINE_PROBE_CAP);
  const survivors = [];
  for (const pl of placements) {
    const g = grid.slice();
    if (isRow) {
      for (let x = 0; x < W; x++) g[idx * W + x] = pl[x];
    } else {
      for (let y = 0; y < H; y++) g[y * W + idx] = pl[y];
    }
    const dr = new Uint8Array(H);
    const dc = new Uint8Array(W);
    if (isRow) dr[idx] = 1;
    else dc[idx] = 1;
    const st = propagate(g, W, H, rows, cols, dr, dc);
    if (st === 'solved') { grid.set(g); return 'solved'; }
    if (st === 'contradiction') continue;
    survivors.push(g);
    if (work >= GLOBAL_WORK_BUDGET) { exhausted = true; return 'stuck'; }
  }
  if (survivors.length === 0) return 'contradiction';
  if (survivors.length === 1) {
    grid.set(survivors[0]);
    return 'changed';
  }
  // Intersect the line cells over survivors.
  let changed = false;
  for (let i = 0; i < L; i++) {
    const pos = isRow ? idx * W + i : i * W + idx;
    if (grid[pos] !== UNKNOWN) continue;
    const v = survivors[0][pos];
    let same = true;
    for (let q = 1; q < survivors.length; q++) {
      if (survivors[q][pos] !== v) { same = false; break; }
    }
    if (same && v !== UNKNOWN) { grid[pos] = v; changed = true; }
  }
  return changed ? 'changed' : 'stuck';
}

// Settle a grid: propagate, then line-probe lines until no line moves.
// Returns 'solved' | 'stuck' | 'contradiction'.
function settle(grid, W, H, rows, cols, workLimit) {
  let st = propagate(grid, W, H, rows, cols);
  if (st !== 'stuck') return st;
  for (let round = 0; round < 200; round++) {
    let changed = false;
    let done = false;
    for (let y = 0; y < H && !done; y++) {
      const r = lineProbeOne(grid, W, H, rows, cols, true, y);
      if (r === 'solved') return 'solved';
      if (r === 'contradiction') return 'contradiction';
      if (r === 'changed') {
        changed = true;
        st = propagate(grid, W, H, rows, cols);
        if (st !== 'stuck') return st;
        done = true;
      }
      if (exhausted || work >= workLimit) { exhausted = true; return 'stuck'; }
    }
    if (done) continue;
    for (let x = 0; x < W; x++) {
      const r = lineProbeOne(grid, W, H, rows, cols, false, x);
      if (r === 'solved') return 'solved';
      if (r === 'contradiction') return 'contradiction';
      if (r === 'changed') {
        changed = true;
        st = propagate(grid, W, H, rows, cols);
        if (st !== 'stuck') return st;
        break;
      }
      if (exhausted || work >= workLimit) { exhausted = true; return 'stuck'; }
    }
    if (!changed) break;
  }
  return 'stuck';
}

// ------------------------------------------------------------ branch choice
// The line (row or column) with the fewest unknown cells. Cheap scan.
function pickBranchLine(grid, W, H) {
  let best = null;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && (!best || n < best.unk)) best = { isRow: true, index: y, unk: n, first };
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && (!best || n < best.unk)) best = { isRow: false, index: x, unk: n, first };
  }
  return best;
}

// ------------------------------------------------------------------- search
// Depth-first search on a grid owned by this call. Returns a solved grid or
// null. workLimit is this instance's line-solve budget.
function dfs(grid, W, H, rows, cols, workLimit) {
  if (exhausted || work >= workLimit) { exhausted = true; return null; }
  let st = settle(grid, W, H, rows, cols, workLimit);
  if (exhausted) return null;
  if (st === 'stuck') {
    st = probe(grid, W, H, rows, cols, workLimit);
    if (exhausted) return null;
    if (st === 'stuck') st = settle(grid, W, H, rows, cols, workLimit);
    if (exhausted) return null;
  }
  if (st === 'solved') return grid;
  if (st === 'contradiction') return null;
  const br = pickBranchLine(grid, W, H);
  if (!br) return null;
  const clue = br.isRow ? rows[br.index] : cols[br.index];
  const L = br.isRow ? W : H;
  const line = new Int8Array(L);
  if (br.isRow) {
    for (let x = 0; x < W; x++) line[x] = grid[br.index * W + x];
  } else {
    for (let y = 0; y < H; y++) line[y] = grid[y * W + br.index];
  }
  const n = countPlacements(line, clue, 100000);
  // Few placements: branch on the whole line (assigns many cells at once).
  if (n > 1 && n <= 32) {
    const placements = enumPlacements(line, clue, 100000);
    for (const p of placements) {
      const g = grid.slice();
      if (br.isRow) {
        for (let x = 0; x < W; x++) g[br.index * W + x] = p[x];
      } else {
        for (let y = 0; y < H; y++) g[y * W + br.index] = p[y];
      }
      const r = dfs(g, W, H, rows, cols, workLimit);
      if (r) return r;
      if (exhausted) return null;
    }
    return null;
  }
  // Otherwise branch on one cell of the line, the one whose filled fraction
  // is closest to a half, trying the likelier value first.
  const frac = fillFractions(line, clue);
  let cell = -1;
  let bestScore = Infinity;
  for (let i = 0; i < L; i++) {
    if (line[i] !== UNKNOWN) continue;
    const d = Math.abs(frac[i] - 0.5);
    if (d < bestScore) { bestScore = d; cell = i; }
  }
  if (cell < 0) return null;
  const order = frac[cell] >= 0.5 ? [FILLED, EMPTY] : [EMPTY, FILLED];
  for (const v of order) {
    const g = grid.slice();
    if (br.isRow) g[br.index * W + cell] = v;
    else g[cell * W + br.index] = v;
    const r = dfs(g, W, H, rows, cols, workLimit);
    if (r) return r;
    if (exhausted) return null;
  }
  return null;
}

function solvePuzzle(W, H, rows, cols) {
  const grid = new Int8Array(W * H);
  const startWork = work;
  const limit = Math.min(GLOBAL_WORK_BUDGET, startWork + PER_INSTANCE_WORK_BUDGET);
  const solved = dfs(grid, W, H, rows, cols, limit);
  return solved || grid;
}

// ---------------------------------------------------------------------- main
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const parts = lines[0].trim().split(/\s+/).map(Number);
  const W = parts[0];
  const H = parts[1];
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = [];
  const cols = [];
  for (let y = 0; y < H; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < W; x++) cols.push(clue(lines[1 + H + x]));
  return { W, H, rows, cols };
}

const IN = process.env.MAKEFUN_INPUT_DIR || '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR || '/output';
const ids = readdirSync(IN).sort();
const jobs = [];
for (const id of ids) {
  let puzzle;
  try {
    puzzle = parsePuzzle(readFileSync(join(IN, id, 'puzzle.txt'), 'utf8'));
  } catch (e) {
    continue;
  }
  jobs.push({ id, puzzle });
}
// Smallest first: cheap instances finish before the big ones draw on the
// shared work budget. Deterministic (size, then id).
jobs.sort((a, b) => (a.puzzle.W * a.puzzle.H - b.puzzle.W * b.puzzle.H) || (a.id < b.id ? -1 : 1));
for (const { id, puzzle } of jobs) {
  const { W, H, rows, cols } = puzzle;
  let grid;
  try {
    grid = solvePuzzle(W, H, rows, cols);
  } catch (e) {
    grid = new Int8Array(W * H);
  }
  const outLines = [];
  for (let y = 0; y < H; y++) {
    let s = '';
    for (let x = 0; x < W; x++) s += grid[y * W + x] === FILLED ? '#' : '.';
    outLines.push(s);
  }
  mkdirSync(join(OUT, id), { recursive: true });
  const path = join(OUT, id, 'solution.txt');
  writeFileSync(path, outLines.join('\n') + '\n');
  chmodSync(path, 0o644);
}
