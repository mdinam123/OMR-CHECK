// OMR auto grid detection. Finds the answer blocks from the filled marks, so no manual corner dragging is needed.
// Input: gray (Float32Array or Uint8 array, length W*H, 0..255), W, H, cfg {blocks, rows, options, group}
// Output: {gap, blocks:[[tl,tr,bl,br],...]} corners as [x,y] pixel coords in the input image, or null.
// Works on a copy resampled to width 900 internally (all constants are tuned for that width).
function omrAutoGridCore(grayIn, Win, Hin, cfg) {
  const Bk = cfg.blocks, rows = cfg.rows, O = cfg.options, g = cfg.group || 0;
  // ---- resample to width 900
  const W = 900, sc = Win / W, H = Math.round(Hin / sc);
  const G = new Float32Array(W * H);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const sx = Math.min(Win - 1, Math.floor(x * sc)), sy = Math.min(Hin - 1, Math.floor(y * sc));
    G[y * W + x] = grayIn[sy * Win + sx];
  }
  // ---- box filters (separable, clamped edges, like scipy 'nearest')
  function box(src, r, op) { // op: 'mean' | 'max'
    const tmp = new Float32Array(W * H), out = new Float32Array(W * H);
    const pass = (inp, outp, horiz) => {
      const n = horiz ? W : H, m = horiz ? H : W;
      for (let j = 0; j < m; j++) {
        for (let i = 0; i < n; i++) {
          let acc = op === 'max' ? -1e9 : 0;
          for (let k = -r; k <= r; k++) {
            let ii = Math.min(n - 1, Math.max(0, i + k));
            const v = horiz ? inp[j * W + ii] : inp[ii * W + j];
            if (op === 'max') { if (v > acc) acc = v; } else acc += v;
          }
          const val = op === 'max' ? acc : acc / (2 * r + 1);
          if (horiz) outp[j * W + i] = val; else outp[i * W + j] = val;
        }
      }
    };
    pass(src, tmp, true); pass(tmp, out, false); return out;
  }
  // faster running mean
  function meanBox(src, r) {
    const tmp = new Float32Array(W * H), out = new Float32Array(W * H);
    for (let y = 0; y < H; y++) { let s = 0; const row = y * W;
      for (let k = -r; k <= r; k++) s += src[row + Math.min(W - 1, Math.max(0, k))];
      for (let x = 0; x < W; x++) { tmp[row + x] = s / (2 * r + 1);
        s += src[row + Math.min(W - 1, x + r + 1)] - src[row + Math.max(0, x - r)]; } }
    for (let x = 0; x < W; x++) { let s = 0;
      for (let k = -r; k <= r; k++) s += tmp[Math.min(H - 1, Math.max(0, k)) * W + x];
      for (let y = 0; y < H; y++) { out[y * W + x] = s / (2 * r + 1);
        s += tmp[Math.min(H - 1, y + r + 1) * W + x] - tmp[Math.max(0, y - r) * W + x]; } }
    return out;
  }
  let bg = meanBox(G, 12); bg = box(bg, 12, 'max'); bg = meanBox(bg, 25);
  const D = new Uint8Array(W * H);
  for (let i = 0; i < W * H; i++) D[i] = G[i] / Math.max(bg[i], 1) < 0.55 ? 1 : 0;
  // ---- connected components (4-connectivity, like scipy default)
  const comps = (D, keep) => {
  const lab = new Int32Array(W * H), stack = new Int32Array(W * H);
  const B = []; let nl = 0;
  for (let i = 0; i < W * H; i++) {
    if (!D[i] || lab[i]) continue;
    nl++; let sp = 0; stack[sp++] = i; lab[i] = nl;
    let x0 = 1e9, x1 = -1, y0 = 1e9, y1 = -1, a = 0;
    while (sp) { const p = stack[--sp]; const x = p % W, y = (p / W) | 0; a++;
      if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
      const nb = [x > 0 ? p - 1 : -1, x < W - 1 ? p + 1 : -1, y > 0 ? p - W : -1, y < H - 1 ? p + W : -1];
      for (const q of nb) if (q >= 0 && D[q] && !lab[q]) { lab[q] = nl; stack[sp++] = q; } }
    const w = x1 - x0 + 1, h = y1 - y0 + 1;
    if (a < 8) continue;
    const asp = w / h, fill = a / (w * h);
    if (keep(asp, fill, w, h)) B.push({ x: x0 + w / 2, y: y0 + h / 2, a, w, h });
  }
  return B; };
  // mode "all": every printed bubble (empty rings too), so blank questions still give the grid
  const allMode = cfg.mode === "all";
  let B;
  if (allMode) {
    const D2 = new Uint8Array(W * H);
    for (let i = 0; i < W * H; i++) D2[i] = G[i] / Math.max(bg[i], 1) < 0.82 ? 1 : 0;
    const C = comps(D2, (asp, fill, w, h) => asp > 0.7 && asp < 1.45 && w >= 5 && w <= 30 && fill > 0.25);
    if (C.length < 30) return null;
    // bubble size: the most common component width
    const hist = new Array(32).fill(0); C.forEach((c) => hist[c.w]++);
    let wm = 5; for (let k = 5; k < 31; k++) if (hist[k] + hist[k - 1] + hist[k + 1] > hist[wm] + hist[wm - 1] + hist[wm + 1]) wm = k;
    const B0 = C.filter((c) => c.w >= 0.7 * wm && c.w <= 1.4 * wm && c.h >= 0.7 * wm && c.h <= 1.4 * wm);
    // a bubble has a same-size neighbour in its row (drops timing marks and stray text)
    if (cfg.pointsOnly) { // the bubbles, plus an integral image of darkness for scoring grids
      const I = new Float64Array((W + 1) * (H + 1));
      for (let y = 0; y < H; y++) { let rs = 0; for (let x = 0; x < W; x++) { rs += Math.max(0, 1 - G[y * W + x] / Math.max(bg[y * W + x], 1)); I[(y + 1) * (W + 1) + x + 1] = I[y * (W + 1) + x + 1] + rs; } }
      return { pts: B0.map((c) => [c.x * sc, c.y * sc]), wm: wm * sc, I, W, H, sc }; }
    B = B0.filter((c) => B0.some((e) => e !== c && Math.abs(e.y - c.y) < 0.35 * wm && Math.abs(e.x - c.x) > 1.1 * wm && Math.abs(e.x - c.x) < 3.2 * wm)).map((c) => ({ x: c.x, y: c.y, a: Math.PI * wm * wm / 4 }));
  } else B = comps(D, (asp, fill) => asp > 0.6 && asp < 1.7 && fill > 0.5);
  if (B.length < 10) return null;
  const pct = (arr, p) => { const s = [...arr].sort((u, v) => u - v); const k = (s.length - 1) * p / 100, f = Math.floor(k), c = Math.ceil(k); return s[f] + (s[c] - s[f]) * (k - f); };
  const median = arr => pct(arr, 50);
  const areas = B.map(b => b.a), a75 = pct(areas, 75);
  const A = allMode ? areas[0] : median(areas.filter(v => v > a75));
  const M = B.filter(b => b.a > 0.55 * A && b.a < 2.2 * A);
  const d = Math.sqrt(A * 4 / Math.PI);
  const X = M.map(m => m.x), Y = M.map(m => m.y), n = M.length;
  // ---- row pitch from vertical neighbours
  let dys = [];
  for (let i = 0; i < n; i++) { let best = 1e9;
    for (let j = 0; j < n; j++) { const dx = Math.abs(X[j] - X[i]), dy = Y[j] - Y[i];
      if (dx < 0.6 * d && dy > 0.8 * d && dy < 4 * d && dy < best) best = dy; }
    if (best < 1e9) dys.push(best); }
  if (dys.length < 5) return null;
  const q25 = pct(dys, 25); const rp = median(dys.filter(v => v > 0.7 * q25 && v < 1.35 * q25));
  const linspace = (a, b, k) => Array.from({ length: k }, (_, i) => a + (b - a) * i / (k - 1));
  let best = null;
  for (const gap of cfg.gaps || [1.0, 0.7, 0.5, 1.5, 0.0]) {
    const P = Array.from({ length: rows }, (_, i) => g ? i + Math.floor(i / g) * gap : i);
    const hgt = P[rows - 1] * rp; const ys = [...Y].sort((u, v) => u - v);
    let y0 = ys[0], bc = -1;
    if (allMode) {
      // the answer grid is the lowest bubble grid: find its last row, then the best window ending there
      const need = Math.max(8, 0.5 * Bk * O); let ylast = null, skip = cfg.skip || 0, prev = null;
      for (let t = ys.length - 1; t >= 0 && ylast == null; t--) { if (prev != null && prev - ys[t] < 0.6 * rp) continue;
        let c = 0; for (const v of Y) if (Math.abs(v - ys[t]) < 0.4 * rp) c++;
        if (c >= need) { if (skip-- <= 0) ylast = ys[t]; else prev = ys[t]; } }
      if (ylast == null) continue;
      for (const yy of ys) { if (yy < ylast - hgt - 0.8 * rp || yy > ylast - hgt + 0.8 * rp) continue;
        let c = 0; for (const v of Y) if (v >= yy - 0.3 * rp && v <= yy + hgt + 0.3 * rp) c++; if (c > bc) { bc = c; y0 = yy; } }
    } else
    for (const yy of ys) { let c = 0; for (const v of Y) if (v >= yy - 0.3 * rp && v <= yy + hgt + 0.3 * rp) c++; if (c > bc) { bc = c; y0 = yy; } }
    const sel = Y.map(v => v >= y0 - 0.5 * rp && v <= y0 + hgt + 0.5 * rp);
    const mw = allMode ? 0.6 : g + 1.5; const selw = Y.map(v => v >= y0 - mw * rp && v <= y0 + hgt + mw * rp);
    const xs = X.filter((_, i) => sel[i]).sort((u, v) => u - v);
    if (xs.length < Bk * 3) continue;
    const gaps = xs.slice(1).map((v, i) => [v - xs[i], i]).sort((u, v) => v[0] - u[0]).slice(0, Bk - 1).map(z => z[1]).sort((u, v) => u - v);
    const edges = [xs[0] - 1, ...gaps.map(c => (xs[c] + xs[c + 1]) / 2), xs[xs.length - 1] + 1];
    const bl = [];
    for (let b = 0; b < Bk; b++) { const bx = [], by = [];
      for (let i = 0; i < n; i++) if (selw[i] && X[i] > edges[b] && X[i] < edges[b + 1]) { bx.push(X[i]); by.push(Y[i]); }
      bl.push([bx, by]); }
    if (bl.some(z => z[0].length < 3)) continue;
    const spans = bl.filter(z => z[0].length > 5).map(z => pct(z[0], 95) - pct(z[0], 5));
    if (!spans.length) continue;
    const sx = median(spans) / (O - 1);
    const xsearch = (bx, by, lo, hi, sxfix) => {
      let bb = null; const ym = by.reduce((s, v) => s + v, 0) / by.length;
      const sxs = sxfix ? [sxfix] : linspace(0.55 * sx, 1.2 * sx, 40);
      for (const kx of linspace(-0.12, 0.12, 13)) {
        const f = bx.map((v, i) => v - kx * (by[i] - ym)); const fmin = Math.min(...f), fmax = Math.max(...f);
        for (const sxx of sxs) {
          const a = lo == null ? fmin - sxx : lo, b = hi == null ? fmax : hi;
          for (let x0 = a; x0 < b; x0 += sxx / 10) { let s = 0;
            for (const fv of f) { const o = Math.round((fv - x0) / sxx); if (o < 0 || o > O - 1) continue; const dd = (fv - x0 - sxx * o) / (0.12 * sxx); s += Math.exp(-dd * dd); }
            if (!bb || s > bb[0]) bb = [s, sxx, x0, kx]; } } }
      return { sx: bb[1], x0: bb[2], kx: bb[3], ym };
    };
    const ysearch = (by, lo, hi, syfix) => {
      let bb = null; const sys = syfix ? [syfix] : linspace(0.85 * rp, 1.15 * rp, 25);
      const bmin = Math.min(...by), bmax = Math.max(...by);
      for (const sy of sys) { const a = lo == null ? bmin - 2 * rp : lo, b = hi == null ? bmax : hi;
        for (let yy0 = a; yy0 < b; yy0 += rp / 8) {
          const ry = P.map(p => yy0 + sy * p); let s = 0; const hit = new Uint8Array(rows);
          for (const v of by) { let md = 1e9;
            for (let r = 0; r < rows; r++) { const dd = Math.abs(v - ry[r]); if (dd < md) md = dd; if (dd < 0.35 * sy) hit[r] = 1; }
            const z = md / (0.18 * rp); s += Math.exp(-z * z); }
          let empty = 0; for (let r = 0; r < rows; r++) if (!hit[r]) empty++;
          s -= 0.3 * empty;
          if (!bb || s > bb[0]) bb = [s, yy0, sy]; } }
      return { score: bb[0], y0: bb[1], sy: bb[2] };
    };
    const F = bl.map(([bx, by]) => Object.assign(xsearch(bx, by), ysearch(by)));
    const robust = (xv, yv, tol) => { let bb = null; const k = xv.length;
      for (let i = 0; i < k; i++) for (let j = i + 1; j < k; j++) {
        const m = (yv[j] - yv[i]) / (xv[j] - xv[i] || 1e-9), c = yv[i] - m * xv[i];
        const inl = yv.map((v, t) => Math.abs(v - (m * xv[t] + c)) < tol); const cnt = inl.filter(Boolean).length;
        if (!bb || cnt > bb.cnt) bb = { inl, m, c, cnt }; }
      // least squares on inliers
      const ix = xv.filter((_, t) => bb.inl[t]), iy = yv.filter((_, t) => bb.inl[t]);
      if (ix.length >= 2) { const mx = ix.reduce((s, v) => s + v, 0) / ix.length, my = iy.reduce((s, v) => s + v, 0) / iy.length;
        let num = 0, den = 0; ix.forEach((v, t) => { num += (v - mx) * (iy[t] - my); den += (v - mx) ** 2; });
        if (den > 0) { bb.m = num / den; bb.c = my - bb.m * mx; } }
      return bb; };
    const sxm = median(F.map(f => f.sx)), sym = median(F.map(f => f.sy));
    let rb = robust(F.map((_, i) => i), F.map(f => f.x0), 0.4 * sxm);
    F.forEach((f, b) => { if (!rb.inl[b] || Math.abs(f.sx - sxm) > 0.08 * sxm) {
      const p = rb.m * b + rb.c; Object.assign(f, xsearch(bl[b][0], bl[b][1], p - 0.5 * sxm, p + 0.5 * sxm, sxm)); } });
    rb = robust(F.map(f => f.x0), F.map(f => f.y0), 1.5 * sym);
    F.forEach((f, b) => { if (!rb.inl[b]) { const p = rb.m * f.x0 + rb.c; Object.assign(f, ysearch(bl[b][1], p - 1.5 * sym, p + 1.5 * sym, sym)); } });
    let score = 0; const blocks = F.map(f => { score += f.score;
      const pt = (r, o) => { const y = f.y0 + f.sy * P[r]; return [(f.x0 + f.sx * o + f.kx * (y - f.ym)) * sc, y * sc]; };
      return [pt(0, 0), pt(0, O - 1), pt(rows - 1, 0), pt(rows - 1, O - 1)]; });
    if (!best || score > best.score) best = { score, gap, blocks };
  }
  return best;
}
// Tries the filled marks and every printed bubble, and keeps the grid whose predicted bubbles land best on the bubbles printed on the sheet.
function omrAutoGrid(grayIn, Win, Hin, cfg) {
  let P = null; try { P = omrAutoGridCore(grayIn, Win, Hin, Object.assign({}, cfg, { mode: "all", pointsOnly: true })); } catch (e) {}
  const runs = [];
  if (P) runs.push(Object.assign({}, cfg, { mode: "all", skip: 0 }));
  runs.push(Object.assign({}, cfg, { mode: "filled" }));
  if (P) for (let k = 1; k < 3; k++) runs.push(Object.assign({}, cfg, { mode: "all", skip: k }));
  let best = null;
  for (const c of runs) {
    if (best && best.cover >= 0.9) break;
    let r = null; try { r = omrAutoGridCore(grayIn, Win, Hin, c); } catch (e) { r = null; }
    if (!r) continue;
    r.cover = P ? omrCoverage(r, P, cfg) : 0;
    if (!best || r.cover > best.cover) best = r;
  }
  return best;
}
function omrCoverage(r, P, cfg) {
  const O = cfg.options, rows = cfg.rows, g = cfg.group || 0, pts = P.pts; let hit = 0, tot = 0;
  const cell = P.wm * 2, grid = new Map();
  pts.forEach(([x, y]) => { const k = Math.floor(x / cell) + "," + Math.floor(y / cell); (grid.get(k) || grid.set(k, []).get(k)).push([x, y]); });
  for (const [tl, tr, bl, br] of r.blocks) {
    const Pr = Array.from({ length: rows }, (_, i) => (g ? i + Math.floor(i / g) * r.gap : i)), last = Pr[rows - 1] || 1;
    const sx = Math.hypot(tr[0] - tl[0], tr[1] - tl[1]) / Math.max(1, O - 1), tol = Math.max(0.3 * sx, 0.45 * P.wm);
    for (let i = 0; i < rows; i++) { const v = Pr[i] / last;
      for (let o = 0; o < O; o++) { const u = o / Math.max(1, O - 1);
        const x = (1 - v) * ((1 - u) * tl[0] + u * tr[0]) + v * ((1 - u) * bl[0] + u * br[0]), y = (1 - v) * ((1 - u) * tl[1] + u * tr[1]) + v * ((1 - u) * bl[1] + u * br[1]);
        tot++; const cx = Math.floor(x / cell), cy = Math.floor(y / cell); let ok = false;
        for (let a = -1; a <= 1 && !ok; a++) for (let b = -1; b <= 1 && !ok; b++) for (const [px, py] of grid.get(cx + a + "," + (cy + b)) || []) if (Math.hypot(px - x, py - y) < tol) { ok = true; break; }
        if (ok) hit++; } } }
  return tot ? hit / tot : 0;
}

// Student detail grids of the MLS sheet, as positions relative to the answer frame:
// origin = Q1 option A, u axis = to the last option of row 1 in the last block, v axis = down to the last row of block 1.
const OMR_INFO_UV = {
  name: { r: 26, c: 30, uv2: [[-2.5804, 0.0048], [-0.4062, 0.0048], [-2.3159, 1.0168], [-0.1416, 1.0168]], uv: [[-0.0464, -0.7427], [0.5692, -0.7345], [-0.0361, -0.0455], [0.5796, -0.0374]] },
  set: { r: 4, c: 1, uv2: [[-0.2126, 0.0036], [-0.2126, 0.0036], [-0.1189, 0.3618], [-0.1189, 0.3618]], uv: [[0.6241, -0.7346], [0.6241, -0.7346], [0.6278, -0.4879], [0.6278, -0.4879]] },
  roll: { r: 10, c: 7, uv: [[0.6845, -0.7363], [0.8634, -0.7339], [0.6882, -0.4896], [0.8671, -0.4872]] },
  subj: { r: 10, c: 3, uv: [[0.9066, -0.7325], [0.977, -0.7316], [0.9102, -0.4899], [0.9806, -0.489]] },
  mob: { r: 10, c: 10, uv: [[0.617, -0.3009], [0.9001, -0.2972], [0.6207, -0.0484], [0.9039, -0.0447]] },
  tid: { r: 10, c: 2, uv: [[0.9421, -0.2983], [0.9908, -0.2976], [0.9458, -0.0466], [0.9945, -0.0459]] },
};
// Places each detail grid from the detected answer blocks, then slides and stretches it onto the printed bubbles.
// Returns { key: [tl,tr,bl,br] } in input pixels, or null.
function omrInfoGrids(grayIn, Win, Hin, cfg, blocks) {
  if (!blocks || blocks.length < 2) return null;
  let P = null; try { P = omrAutoGridCore(grayIn, Win, Hin, Object.assign({}, cfg, { mode: "all", pointsOnly: true })); } catch (e) {}
  if (!P) return null;
  const O = blocks[0][0], U = blocks[blocks.length - 1][1], V = blocks[0][2];
  const map = ([u, v]) => [O[0] + u * (U[0] - O[0]) + v * (V[0] - O[0]), O[1] + u * (U[1] - O[1]) + v * (V[1] - O[1])];
  const cell = P.wm * 2, grid = new Map();
  P.pts.forEach(([x, y]) => { const k = Math.floor(x / cell) + "," + Math.floor(y / cell); (grid.get(k) || grid.set(k, []).get(k)).push([x, y]); });
  const near = (x, y, tol) => { const cx = Math.floor(x / cell), cy = Math.floor(y / cell);
    for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) for (const [px, py] of grid.get(cx + a + "," + (cy + b)) || []) if (Math.abs(px - x) < tol && Math.abs(py - y) < tol) return 1;
    return 0; };
  const out = {};
  const fit = (k, q, span) => {
    const f = OMR_INFO_UV[k];
    const lerp = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
    const pts = (Q) => { const r = []; for (let i = 0; i < f.r; i++) { const v = f.r > 1 ? i / (f.r - 1) : 0, L = lerp(Q[0], Q[2], v), R = lerp(Q[1], Q[3], v);
      for (let j = 0; j < f.c; j++) r.push(lerp(L, R, f.c > 1 ? j / (f.c - 1) : 0)); } return r; };
    const rsp = Math.hypot(q[2][0] - q[0][0], q[2][1] - q[0][1]) / Math.max(1, f.r - 1);
    const csp = f.c > 1 ? Math.hypot(q[1][0] - q[0][0], q[1][1] - q[0][1]) / (f.c - 1) : rsp;
    let tol = 0.35 * Math.min(rsp, csp), tol2 = tol;
    const cx0 = (q[0][0] + q[3][0]) / 2, cy0 = (q[0][1] + q[3][1]) / 2;
    const tf = (Q, dx, dy, sx, sy) => Q.map(([x, y]) => [cx0 + (x - cx0) * sx + dx, cy0 + (y - cy0) * sy + dy]);
    // image score: dark inside each bubble, light at the paper between bubbles
    const bm = (x, y, r) => { x /= P.sc; y /= P.sc; r = Math.max(1, r / P.sc);
      const x0 = Math.max(0, Math.round(x - r)), x1 = Math.min(P.W, Math.round(x + r) + 1), y0 = Math.max(0, Math.round(y - r)), y1 = Math.min(P.H, Math.round(y + r) + 1);
      if (x1 <= x0 || y1 <= y0) return 0; const w1 = P.W + 1;
      return (P.I[y1 * w1 + x1] - P.I[y0 * w1 + x1] - P.I[y1 * w1 + x0] + P.I[y0 * w1 + x0]) / ((x1 - x0) * (y1 - y0)); };
    const rb = 0.3 * Math.min(rsp, csp), rg = Math.max(1, 0.12 * Math.min(rsp, csp)), hx = 0.5 * csp, hy = 0.5 * rsp;
    const score = (Q) => pts(Q).reduce((t, [x, y]) => t + bm(x, y, rb) - 0.25 * (bm(x - hx, y - hy, rg) + bm(x + hx, y - hy, rg) + bm(x - hx, y + hy, rg) + bm(x + hx, y + hy, rg)), 0);
    let best = { s: -1, dx: 0, dy: 0, sx: 1, sy: 1 };
    const step = 0.25 * Math.min(rsp, csp);
    for (let dy = -span * rsp; dy <= span * rsp + 1e-9; dy += step) for (let dx = -span * csp; dx <= span * csp + 1e-9; dx += step) {
      const s = score(tf(q, dx, dy, 1, 1)); if (s > best.s) best = { s, dx, dy, sx: 1, sy: 1 }; }
    const b0 = { ...best }; tol2 = 0.22 * Math.min(rsp, csp); best.s = -1;
    for (let sx = 0.86; sx <= 1.141; sx += 0.02) for (let sy = 0.86; sy <= 1.141; sy += 0.02)
      for (let ddy = -0.5; ddy <= 0.5; ddy += 0.25) for (let ddx = -0.5; ddx <= 0.5; ddx += 0.25) {
        const dx = b0.dx + ddx * csp, dy = b0.dy + ddy * rsp, s = score(tf(q, dx, dy, sx, sy));
        if (s > best.s) best = { s, dx, dy, sx, sy }; }
    // tilt: the right side may sit higher or lower, the bottom further left or right
    let q1 = tf(q, best.dx, best.dy, best.sx, best.sy), bs = best.s, bq = q1;
    for (let hy = -1; hy <= 1.001; hy += 0.25) for (let hx = -1; hx <= 1.001; hx += 0.25)
      for (let ddy = -0.5; ddy <= 0.5; ddy += 0.25) for (let ddx = -0.5; ddx <= 0.5; ddx += 0.25) {
        const Q = q1.map(([x, y], i) => [x + ddx * csp + (i >= 2 ? hx * csp : 0), y + ddy * rsp + (i % 2 ? hy * rsp : 0)]);
        const s = score(Q); if (s > bs) { bs = s; bq = Q; } }
    out[k] = { q: bq, cover: bs / (f.r * f.c) };
  };
  // the small boxed grids first, from the answer frame
  for (const k of ["roll", "subj", "mob", "tid"]) fit(k, OMR_INFO_UV[k].uv.map(map), 2.5);
  // name and set from the roll and mobile grids, which sit right beside them
  const R0 = out.roll.q[0], M2 = out.mob.q[2], M3 = out.mob.q[3];
  const map2 = ([u, v]) => [R0[0] + u * (M3[0] - M2[0]) + v * (M2[0] - R0[0]), R0[1] + u * (M3[1] - M2[1]) + v * (M2[1] - R0[1])];
  for (const k of ["name", "set"]) fit(k, OMR_INFO_UV[k].uv2.map(map2), 1.6);
  return out;
}
if (typeof module !== 'undefined') module.exports = { omrAutoGrid, omrAutoGridCore, omrCoverage, omrInfoGrids };
