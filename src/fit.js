// Output-error fit of actuator parameters: Levenberg-Marquardt on log-parameters, multi-start over delay
// and damping split, uncertainty from the Jacobian inflated by residual autocorrelation.
import { simulate, simulateSegments, velocity, interp, DT } from './model.js';

export const PARAMS = {
  position: ['armature', 'damping', 'frictionloss', 'kv', 'tauMax', 'delay'],
  torque: ['armature', 'damping', 'frictionloss', 'delay'],
};
const MAX_LOG_SD = Math.log(10) / 2;
const FLOOR = { armature: 1e-6, damping: 1e-6, frictionloss: 1e-6, kv: 1e-6, tauMax: 1e-3, delay: 1e-5 };

// Resample a log onto the simulator grid (1 kHz).
export function resample(log) {
  const t0 = log.t[0], n = Math.round((log.t[log.t.length - 1] - t0) / DT) + 1;
  const t = Float64Array.from({ length: n }, (_, k) => t0 + k * DT);
  const at = y => { const f = interp(log.t, y); return t.map(f); };
  return { t, cmd: at(log.cmd), q: at(log.q) };
}

function solve(A, b) { // Gaussian elimination with partial pivoting, small dense systems
  const n = b.length, M = A.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    [M[c], M[p]] = [M[p], M[c]];
    if (Math.abs(M[c][c]) < 1e-300) return null;
    for (let r = c + 1; r < n; r++) { const f = M[r][c] / M[c][c]; for (let k = c; k <= n; k++) M[r][k] -= f * M[c][k]; }
  }
  const x = new Array(n);
  for (let r = n - 1; r >= 0; r--) { let s = M[r][n]; for (let k = r + 1; k < n; k++) s -= M[r][k] * x[k]; x[r] = s / M[r][r]; }
  return x;
}
const inverse = A => A.map((_, j) => solve(A, A.map((__, i) => (i === j ? 1 : 0)))).reduce((I, col, j) => (col && I.forEach((r, i) => (r[j] = col[i])), I), A.map(r => r.map(() => 0)));

// Equation-error least squares on smoothed derivatives: a rough, fast initial guess.
// Position mode: samples where the drive is probably saturated are dropped iteratively.
function initialGuess(d, mode, known) {
  const S = [];
  for (let k = 10; k < d.q.length - 10; k += 2) {
    const v = velocity(d.q, k), a = (velocity(d.q, k + 4) - velocity(d.q, k - 4)) / (8 * DT);
    if (Math.abs(v) > 1e-3) S.push({ v, a, u: mode === 'position' ? known.kp * (d.cmd[k] - d.q[k]) : d.cmd[k] });
  }
  let x = [0.01, 0.1, 0.1], tauMax = Infinity;
  for (let iter = 0; iter < 4; iter++) {
    const rows = S.filter(s => Math.abs(s.u) < 0.8 * tauMax);
    if (rows.length < 20) break;
    const f = s => [s.a, s.v, Math.sign(s.v)];
    const A = [0, 1, 2].map(i => [0, 1, 2].map(j => rows.reduce((t, s) => t + f(s)[i] * f(s)[j], 0)));
    const b = [0, 1, 2].map(i => rows.reduce((t, s) => t + f(s)[i] * s.u, 0));
    x = solve(A, b) ?? x;
    if (mode !== 'position') break;
    const tau = S.map(s => Math.abs(x[0] * s.a + x[1] * s.v + x[2] * Math.sign(s.v))).sort((p, q) => p - q);
    tauMax = tau[Math.floor(0.99 * (tau.length - 1))];
  }
  return { armature: Math.max(Math.abs(x[0]), 1e-4), dampingTotal: Math.max(x[1], 1e-3), frictionloss: Math.max(x[2], 1e-3), tauMax: Number.isFinite(tauMax) ? tauMax : 1e3 };
}

export function fit(log, { mode = 'position', known = {}, loadInertia = 1e-5, seg = 500, onProgress } = {}) {
  if (mode === 'position' && !(known.kp > 0)) throw new Error('Position mode needs kp (from the drive config): only ratios to kp are observable from position data.');
  const d = resample(log);
  const n = d.q.length, cmdAt = interp(d.t.map(x => x - d.t[0]), d.cmd);
  const free = PARAMS[mode].filter(k => !(known[k] >= 0));
  const base = { kp: 0, kv: 0, tauMax: 1e9, loadInertia, ...known };
  const toP = th => { const p = { ...base }; free.forEach((k, i) => (p[k] = Math.exp(th[i]))); return p; };
  const residual = th => { const s = simulateSegments(toP(th), mode, cmdAt, d.q, seg); for (let k = 0; k < n; k++) s[k] -= d.q[k]; return s; };
  const sse = r => { let s = 0; for (const x of r) s += x * x; return Number.isFinite(s) ? s : Infinity; };

  const jacobian = (th, r) => free.map((_, i) => { const t2 = [...th]; t2[i] += 1e-4; const r2 = residual(t2); for (let k = 0; k < n; k++) r2[k] = (r2[k] - r[k]) / 1e-4; return r2; });
  const gram = J => J.map(a => J.map(b => { let s = 0; for (let k = 0; k < n; k++) s += a[k] * b[k]; return s; }));

  function lm(th, iters) {
    let r = residual(th), cost = sse(r), lambda = 1e-2;
    for (let it = 0; it < iters; it++) {
      const J = jacobian(th, r), A = gram(J);
      const g = J.map(a => { let s = 0; for (let k = 0; k < n; k++) s += a[k] * r[k]; return s; });
      let improved = false;
      for (let tries = 0; tries < 12 && !improved; tries++) {
        const step = solve(A.map((row, i) => row.map((x, j) => (i === j ? x * (1 + lambda) + 1e-12 : x))), g.map(x => -x));
        if (!step) { lambda *= 10; continue; }
        const t2 = th.map((x, i) => Math.min(Math.max(x + Math.max(-2, Math.min(2, step[i])), Math.log(FLOOR[free[i]])), 12));
        const r2 = residual(t2), c2 = sse(r2);
        if (c2 < cost) { improved = (cost - c2) / cost > 1e-9; th = t2; r = r2; cost = c2; lambda = Math.max(lambda / 3, 1e-9); }
        else lambda *= 4;
      }
      if (!improved) break;
    }
    return { th, r, cost };
  }

  const g0 = initialGuess(d, mode, known);
  const starts = [];
  for (const delay of [0.001, 0.006, 0.015, 0.03]) {
    for (const split of mode === 'position' ? [0.15, 0.5, 0.85] : [1]) {
      for (const tm of mode === 'position' ? [0.6, 1, 1.6] : [1]) {
        const p = { armature: g0.armature, damping: g0.dampingTotal * split, kv: g0.dampingTotal * (1 - split), frictionloss: g0.frictionloss, tauMax: g0.tauMax * tm, delay };
        starts.push(free.map(k => Math.log(Math.max(p[k], FLOOR[k]))));
      }
    }
  }
  let best = null;
  starts.forEach((th, i) => {
    const s = lm(th, 8);
    if (!best || s.cost < best.cost) best = s;
    onProgress?.((i + 1) / (starts.length + 1));
  });
  best = lm(best.th, 200);
  onProgress?.(1);

  // Uncertainty: Gauss-Newton covariance in log space, scaled by residual variance and autocorrelation time.
  const r = best.r, J = jacobian(best.th, r);
  const sigma2 = best.cost / Math.max(1, n - free.length);
  let tau = 1;
  const mean = r.reduce((a, b) => a + b, 0) / n, v0 = r.reduce((a, b) => a + (b - mean) ** 2, 0);
  for (let lag = 1; lag < Math.min(n / 4, 2000); lag++) {
    let c = 0;
    for (let k = lag; k < n; k++) c += (r[k] - mean) * (r[k - lag] - mean);
    if (c <= 0) break;
    tau += 2 * c / v0;
  }
  const C = inverse(gram(J)).map(row => row.map(x => x * sigma2 * tau));
  const p = toP(best.th);
  const out = {};
  free.forEach((k, i) => {
    const sd = Math.min(Math.sqrt(Math.max(C[i][i], 0)) || Infinity, MAX_LOG_SD); // unresolved => capped at x/÷10
    const w = Math.max(2 * sd, 0.1); // never narrower than ±10%: units differ, temperature drifts
    out[k] = { value: p[k], logSd: sd, range: [p[k] * Math.exp(-w), p[k] * Math.exp(w)], fitted: true };
  });
  for (const k of Object.keys(known)) out[k] = { value: known[k], fitted: false };
  const corr = {};
  free.forEach((a, i) => free.forEach((b, j) => { if (j > i) corr[`${a}/${b}`] = C[i][j] / Math.sqrt(C[i][i] * C[j][j]); }));

  let ss = 0; const qm = d.q.reduce((a, b) => a + b, 0) / n;
  for (const x of d.q) ss += (x - qm) ** 2;
  return {
    mode, params: out, p, corr,
    rmse: Math.sqrt(best.cost / n), vaf: 1 - best.cost / ss, n, tauCorr: tau,
    t: d.t, cmd: d.cmd, q: d.q, qFit: simulateSegments(p, mode, cmdAt, d.q, seg), seg,
    warnings: warnings(out, corr, mode),
  };
}

function warnings(out, corr, mode) {
  const w = [];
  for (const [k, v] of Object.entries(out)) if (v.fitted && v.logSd > 0.35) w.push(`${k} is poorly determined by this log (±${Math.round(100 * (Math.exp(2 * v.logSd) - 1))}%).${k === 'tauMax' ? ' The drive never hit its torque limit: add large steps.' : k === 'frictionloss' ? ' Add slow motion and direction reversals.' : ''}`);
  if (mode === 'position' && Math.abs(corr['damping/kv'] ?? 0) > 0.95) w.push('damping and kv trade off against each other: only their sum is pinned down unless the drive saturates. Their sum is still reliable.');
  return w;
}

// Held-out check: 0.5 s-horizon prediction error, plus full open-loop replay (meaningful for position mode).
export function replay(p, mode, log, seg = 500) {
  const d = resample(log), n = d.q.length, cmdAt = interp(d.t.map(x => x - d.t[0]), d.cmd);
  const qSeg = simulateSegments(p, mode, cmdAt, d.q, seg);
  const qFull = simulate(p, mode, cmdAt, n, d.q[0], velocity(d.q, 0));
  const rms = s => { let e = 0; for (let k = 0; k < n; k++) e += (s[k] - d.q[k]) ** 2; return Math.sqrt(e / n); };
  return { t: d.t, q: d.q, qSeg, qFull, rmse: rms(qSeg), rmseFull: rms(qFull) };
}
