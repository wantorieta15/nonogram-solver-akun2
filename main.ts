// Nonogram solver — Akun 2.
// Strategy (structurally different from placement enumeration + MRV line choice):
//  1. Line solving by two-pass dynamic programming over block placements.
//     For each line we build a forward DP (blocks placeable in a prefix) and a
//     backward DP (blocks placeable in a suffix) and derive, for every cell,
//     whether it can be filled in some feasible placement (via a difference
//     array over all feasible block starts) and whether it can be empty in
//     some feasible placement (via a prefix/suffix split at the cell). Cells
//     forced one way in every feasible placement are fixed. No placement is
//     ever enumerated: everything is prefix/suffix feasibility.
//  2. When propagation stalls, CELL PROBING (fully-probing style): pick one
//     unknown cell from the most constrained line (smallest slack, then the
//     cell covered by the fewest feasible block starts), try both values with
//     full propagation in each branch, recurse. State is a plain Int8Array
//     grid copied per branch (copy-on-write).
//  3. Work is budgeted by probe/search node count, never by the clock, so two
//     runs write byte-identical output. A puzzle that exhausts its budget is
//     answered with its best propagated partial grid (unknowns written '.'),
//     always in the required format, never a crash, never an empty answer.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Work budgets (node counts, deterministic across runs).
const FP_CAP = 20000; // full-probing nodes per puzzle
const DFS_CAP = 1000; // depth-first search nodes per puzzle
const GLOBAL_NODES = 50000; // nodes over the whole set

const MAXN = 70;
const MAXK = 70;
// Scratch buffers, reused by every line analysis (single-threaded, sequential).
const dp = new Uint8Array((MAXK + 1) * (MAXN + 1));
const sf = new Uint8Array((MAXK + 1) * (MAXN + 1));
const prefE = new Int16Array(MAXN + 1);
const diff = new Int32Array(MAXN + 1);
const cover = new Int32Array(MAXN);
const possE = new Uint8Array(MAXN);

/**
 * Analyse one line: fill dp/sf/cover/possE scratch.
 * line: Int8Array length n (0 unknown, 1 filled, 2 empty); clue: block lengths.
 * Returns -1 when no placement satisfies the known cells, else 0.
 * cover[p] = number of feasible (block, start) pairs covering cell p.
 * possE[p] = 1 when some feasible placement leaves cell p empty.
 */
function analyze(line, clue, n) {
  const k = clue.length;
  if (k === 0) {
    for (let p = 0; p < n; p++) {
      if (line[p] === FILLED) return -1;
      cover[p] = 0;
      possE[p] = 1;
    }
    return 0;
  }
  for (let i = 0; i <= n; i++) prefE[i] = 0;
  for (let i = 0; i < n; i++) prefE[i + 1] = prefE[i] + (line[i] === EMPTY ? 1 : 0);
  const W = n + 1;
  // Forward DP: dp[j][i] = first j blocks placeable in the first i cells.
  dp[0] = 1;
  for (let i = 1; i <= n; i++) dp[i] = line[i - 1] !== FILLED && dp[i - 1] ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const L = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    for (let i = 0; i <= n; i++) {
      let v = 0;
      if (i > 0 && line[i - 1] !== FILLED && dp[base + i - 1]) {
        v = 1;
      } else if (i >= L && prefE[i] - prefE[i - L] === 0) {
        const s = i - L;
        if (s === 0) {
          if (j === 1) v = 1;
        } else if (line[s - 1] !== FILLED && dp[prev + s - 1]) {
          v = 1;
        }
      }
      dp[base + i] = v;
    }
  }
  if (!dp[k * W + n]) return -1;
  // Backward DP: sf[j][i] = blocks j..k-1 placeable in cells i..n-1.
  sf[k * W + n] = 1;
  for (let i = n - 1; i >= 0; i--) sf[k * W + i] = line[i] !== FILLED && sf[k * W + i + 1] ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const L = clue[j];
    const base = j * W;
    const next = (j + 1) * W;
    for (let i = n; i >= 0; i--) {
      let v = 0;
      if (i < n && line[i] !== FILLED && sf[base + i + 1]) {
        v = 1;
      } else if (i + L <= n && prefE[i + L] - prefE[i] === 0) {
        if (i + L === n) {
          if (j + 1 === k) v = 1;
        } else if (line[i + L] !== FILLED && sf[next + i + L + 1]) {
          v = 1;
        }
      }
      sf[base + i] = v;
    }
  }
  // Feasible block starts -> coverage counts via a difference array.
  for (let i = 0; i <= n; i++) diff[i] = 0;
  for (let j = 0; j < k; j++) {
    const L = clue[j];
    const base = j * W;
    const next = (j + 1) * W;
    for (let s = 0; s + L <= n; s++) {
      if (prefE[s + L] - prefE[s] !== 0) continue;
      const preOK = s === 0 ? j === 0 : line[s - 1] !== FILLED && dp[base + s - 1];
      if (!preOK) continue;
      let sufOK;
      if (s + L === n) sufOK = j + 1 === k;
      else sufOK = line[s + L] !== FILLED && sf[next + s + L + 1];
      if (!sufOK) continue;
      diff[s]++;
      diff[s + L]--;
    }
  }
  let run = 0;
  for (let p = 0; p < n; p++) {
    run += diff[p];
    cover[p] = run;
  }
  // Possibly empty: some split of blocks before/after the cell, cell empty.
  for (let p = 0; p < n; p++) {
    let pe = 0;
    if (line[p] !== FILLED) {
      for (let j = 0; j <= k; j++) {
        if (dp[j * W + p] && sf[j * W + p + 1]) {
          pe = 1;
          break;
        }
      }
    }
    possE[p] = pe;
  }
  return 0;
}

/** Solve one line in place; push changed positions into ch. Returns -1 on contradiction, else 0. */
function solveLine(line, clue, n, ch) {
  const k = clue.length;
  if (k === 0) {
    for (let p = 0; p < n; p++) {
      if (line[p] === FILLED) return -1;
      if (line[p] === UNKNOWN) {
        line[p] = EMPTY;
        ch.push(p);
      }
    }
    return 0;
  }
  // Fast path: a fully known line is checked by a direct clue scan, no DP.
  let hasUnknown = false;
  for (let p = 0; p < n; p++) {
    if (line[p] === UNKNOWN) {
      hasUnknown = true;
      break;
    }
  }
  if (!hasUnknown) {
    let bi = 0;
    let run = 0;
    for (let p = 0; p <= n; p++) {
      if (p < n && line[p] === FILLED) {
        run++;
      } else {
        if (run > 0) {
          if (bi >= k || clue[bi] !== run) return -1;
          bi++;
          run = 0;
        }
      }
    }
    return bi === k ? 0 : -1;
  }
  if (analyze(line, clue, n) < 0) return -1;
  for (let p = 0; p < n; p++) {
    if (line[p] !== UNKNOWN) continue;
    if (cover[p] === 0 && !possE[p]) return -1;
    if (cover[p] === 0) {
      line[p] = EMPTY;
      ch.push(p);
    } else if (!possE[p]) {
      line[p] = FILLED;
      ch.push(p);
    }
  }
  return 0;
}

// Propagate lines to a fixed point. seeds: cell indices whose row/column start
// dirty (null = every line, used once at the root); a branch child only needs
// the two lines through its probed cell. Returns -1 contradiction, 0 stuck, 1 solved.
function propagate(puz, grid, seeds) {
  const { w, h, rows, cols } = puz;
  const rDirty = new Uint8Array(h);
  const cDirty = new Uint8Array(w);
  const rStack = [];
  const cStack = [];
  if (seeds === null) {
    for (let r = 0; r < h; r++) {
      rDirty[r] = 1;
      rStack.push(r);
    }
    for (let c = 0; c < w; c++) {
      cDirty[c] = 1;
      cStack.push(c);
    }
  } else {
    for (const idx of seeds) {
      const r = (idx / w) | 0;
      const c = idx % w;
      if (!rDirty[r]) {
        rDirty[r] = 1;
        rStack.push(r);
      }
      if (!cDirty[c]) {
        cDirty[c] = 1;
        cStack.push(c);
      }
    }
  }
  const ln = new Int8Array(MAXN);
  const ch = [];
  while (rStack.length > 0 || cStack.length > 0) {
    while (rStack.length > 0) {
      const r = rStack.pop();
      rDirty[r] = 0;
      for (let p = 0; p < w; p++) ln[p] = grid[r * w + p];
      ch.length = 0;
      if (solveLine(ln, rows[r], w, ch) < 0) return -1;
      for (const p of ch) {
        grid[r * w + p] = ln[p];
        if (!cDirty[p]) {
          cDirty[p] = 1;
          cStack.push(p);
        }
      }
    }
    while (cStack.length > 0) {
      const c = cStack.pop();
      cDirty[c] = 0;
      for (let p = 0; p < h; p++) ln[p] = grid[p * w + c];
      ch.length = 0;
      if (solveLine(ln, cols[c], h, ch) < 0) return -1;
      for (const p of ch) {
        grid[p * w + c] = ln[p];
        if (!rDirty[p]) {
          rDirty[p] = 1;
          rStack.push(p);
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 0;
  return 1;
}

/** Pick the probe cell: most constrained line, then its least-covered unknown cell. */
function pickLine(puz, grid) {
  const { w, h, rows, cols, rowSlack, colSlack } = puz;
  const rUnk = new Int16Array(h);
  const cUnk = new Int16Array(w);
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === UNKNOWN) {
      rUnk[(i / w) | 0]++;
      cUnk[i % w]++;
    }
  }
  let bestSlack = Infinity;
  let bestIsRow = true;
  let bestIdx = -1;
  for (let r = 0; r < h; r++) {
    if (rUnk[r] > 0 && rowSlack[r] < bestSlack) {
      bestSlack = rowSlack[r];
      bestIsRow = true;
      bestIdx = r;
    }
  }
  for (let c = 0; c < w; c++) {
    if (cUnk[c] > 0 && colSlack[c] < bestSlack) {
      bestSlack = colSlack[c];
      bestIsRow = false;
      bestIdx = c;
    }
  }
  if (bestIdx < 0) return null;
  const ln = new Int8Array(MAXN);
  let clue;
  let n;
  if (bestIsRow) {
    n = w;
    clue = rows[bestIdx];
    for (let p = 0; p < w; p++) ln[p] = grid[bestIdx * w + p];
  } else {
    n = h;
    clue = cols[bestIdx];
    for (let p = 0; p < h; p++) ln[p] = grid[p * w + bestIdx];
  }
  if (analyze(ln, clue, n) < 0) return null;
  // Unknown cells of this line, least-covered first (deterministic order).
  const cells = [];
  for (let p = 0; p < n; p++) if (ln[p] === UNKNOWN) cells.push(p);
  cells.sort((a, b) => cover[a] - cover[b] || a - b);
  return { isRow: bestIsRow, idx: bestIdx, cells };
}

function pickCell(puz, grid) {
  const pick = pickLine(puz, grid);
  if (!pick || pick.cells.length === 0) {
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return i;
    return -1;
  }
  const p = pick.cells[0];
  return pick.isRow ? pick.idx * puz.w + p : p * puz.w + pick.idx;
}

function overBudget(budget) {
  return budget.nodes - budget.start > budget.cap || budget.nodes > GLOBAL_NODES;
}

/**
 * Fully probing: for every unknown cell of the most constrained line, try
 * both values with full propagation on a copy. A value that contradicts
 * proves the cell the other way, so the cell is fixed in the grid and
 * propagation resumes; a value that solves the puzzle returns that grid.
 * Returns a solved grid, or 0 (probing fixed nothing: truly stuck),
 * -1 (contradiction), null (budget spent). Mutates grid in place.
 */
function probe(puz, grid, budget) {
  for (;;) {
    const pick = pickLine(puz, grid);
    if (!pick) return 0;
    let fixedCell = -1;
    let fixedVal = 0;
    for (const p of pick.cells) {
      const cell = pick.isRow ? pick.idx * puz.w + p : p * puz.w + pick.idx;
      budget.nodes++;
      if (overBudget(budget)) return null;
      let trial = grid.slice();
      trial[cell] = FILLED;
      let st = propagate(puz, trial, [cell]);
      if (st === 1) return trial;
      if (st < 0) {
        fixedCell = cell;
        fixedVal = EMPTY;
        break;
      }
      budget.nodes++;
      if (overBudget(budget)) return null;
      trial = grid.slice();
      trial[cell] = EMPTY;
      st = propagate(puz, trial, [cell]);
      if (st === 1) return trial;
      if (st < 0) {
        fixedCell = cell;
        fixedVal = FILLED;
        break;
      }
    }
    if (fixedCell < 0) return 0;
    grid[fixedCell] = fixedVal;
    budget.nodes++;
    if (overBudget(budget)) return null;
    const st = propagate(puz, grid, [fixedCell]);
    if (st < 0) return -1;
    if (st === 1) return grid;
  }
}

/**
 * One full-probing round: probe EVERY unknown cell, both values, with full
 * propagation on a copy. A value that contradicts proves the cell the other
 * way; the fix is applied to the grid and the grid is re-propagated at once,
 * so the grid stays at a fixed point throughout. Returns the number of cells
 * fixed, -2 when a trial solved the puzzle (grid updated), -1 when the work
 * budget is spent, -3 on contradiction.
 */
function fullProbeRound(puz, grid, budget) {
  let fixed = 0;
  // Probe the most constrained cells first (lowest row+column slack), so a
  // round that can fix anything finds it early; a round that fixes nothing
  // in its first 1000 probes is abandoned as ineffective.
  const cells = [];
  for (let cell = 0; cell < grid.length; cell++) {
    if (grid[cell] === UNKNOWN) cells.push(cell);
  }
  cells.sort((a, b) => {
    const ka = puz.rowSlack[(a / puz.w) | 0] + puz.colSlack[a % puz.w];
    const kb = puz.rowSlack[(b / puz.w) | 0] + puz.colSlack[b % puz.w];
    return ka - kb || a - b;
  });
  let probes = 0;
  for (const cell of cells) {
    if (grid[cell] !== UNKNOWN) continue;
    if (probes >= 1000 && fixed === 0) return 0;
    probes++;
    budget.nodes++;
    if (overBudget(budget)) return -1;
    let trial = grid.slice();
    trial[cell] = FILLED;
    let st = propagate(puz, trial, [cell]);
    if (st === 1) {
      grid.set(trial);
      return -2;
    }
    if (st < 0) {
      grid[cell] = EMPTY;
      fixed++;
    } else {
      probes++;
      budget.nodes++;
      if (overBudget(budget)) return -1;
      trial = grid.slice();
      trial[cell] = EMPTY;
      st = propagate(puz, trial, [cell]);
      if (st === 1) {
        grid.set(trial);
        return -2;
      }
      if (st < 0) {
        grid[cell] = FILLED;
        fixed++;
      } else {
        continue;
      }
    }
    const st2 = propagate(puz, grid, [cell]);
    if (st2 < 0) return -3;
    if (st2 === 1) return -2;
  }
  return fixed;
}

/**
 * Fully probing in rounds until it stalls. Stops early when a round fixes
 * almost nothing (probing is ineffective on that puzzle) so no work is
 * wasted on flat instances. Returns a solved grid, 0 (stuck), -1
 * (contradiction), or null (budget spent). Mutates grid in place.
 */
function fullProbe(puz, grid, budget) {
  for (let round = 0; round < 12; round++) {
    let unk = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unk++;
    if (unk === 0) return grid;
    const f = fullProbeRound(puz, grid, budget);
    if (f === -2) return grid;
    if (f === -1) return null;
    if (f === -3) return -1;
    if (f === 0) return 0;
    if (f < Math.max(5, (unk / 100) | 0)) return 0;
  }
  return 0;
}
function search(puz, grid, budget, seeds) {
  budget.nodes++;
  if (overBudget(budget)) return null;
  const st = propagate(puz, grid, seeds);
  if (st < 0) return null;
  if (st === 1) return grid;
  const pr = probe(puz, grid, budget);
  if (pr === null) return null;
  if (pr === -1) return null;
  if (pr !== 0) return pr;
  if (overBudget(budget)) return null;
  const cell = pickCell(puz, grid);
  if (cell < 0) return null;
  let branch = grid.slice();
  branch[cell] = FILLED;
  let r = search(puz, branch, budget, [cell]);
  if (r) return r;
  if (overBudget(budget)) return null;
  branch = grid.slice();
  branch[cell] = EMPTY;
  return search(puz, branch, budget, [cell]);
}

/** Solve one puzzle; on failure return the best propagated grid (never empty). */
function solvePuzzle(puz, budget) {
  const grid = new Int8Array(puz.w * puz.h);
  const st = propagate(puz, grid, null);
  if (st === 1) return grid;
  if (st < 0) return grid;
  budget.start = budget.nodes;
  budget.cap = FP_CAP;
  const fp = fullProbe(puz, grid, budget);
  if (fp === null) return grid;
  if (fp === -1) return grid;
  if (fp !== 0) return fp;
  budget.start = budget.nodes;
  budget.cap = DFS_CAP;
  const solved = search(puz, grid, budget, []);
  if (solved) return solved;
  return grid;
}

function parsePuzzle(text) {
  const lines = text.split('\n');
  const [w, h] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  const rows = [];
  const cols = [];
  for (let r = 0; r < h; r++) rows.push(clue(lines[1 + r]));
  for (let c = 0; c < w; c++) cols.push(clue(lines[1 + h + c]));
  const slack = (cl, n) => {
    const sum = cl.reduce((a, b) => a + b, 0);
    return n - (sum + Math.max(0, cl.length - 1));
  };
  return {
    w,
    h,
    rows,
    cols,
    rowSlack: rows.map((cl) => slack(cl, w)),
    colSlack: cols.map((cl) => slack(cl, h)),
  };
}

function gridText(puz, grid) {
  const out = [];
  for (let r = 0; r < puz.h; r++) {
    let s = '';
    for (let c = 0; c < puz.w; c++) s += grid[r * puz.w + c] === FILLED ? '#' : '.';
    out.push(s);
  }
  return out.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const budget = { nodes: 0, start: 0, cap: FP_CAP };
for (const id of readdirSync(I).sort()) {
  const puz = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const grid = solvePuzzle(puz, budget);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puz, grid));
}
