// Single-joint actuator, stepped the way MuJoCo steps it (integrator="implicitfast", default solref/solimp),
// so parameters fitted here drop straight into an MJCF file.
//   M qacc = u(q, v) - damping v + f_friction
//   u = clip(kp (c - q) - kv v, +-tau_max)   (position actuator)   or   clip(c, +-tau_max)   (motor)
//   c = command delayed by `delay`
export const DT = 0.001;
const SOLIMP_D0 = 0.9, SOLIMP_DMAX = 0.95, SOLREF_TC = 0.02; // MuJoCo defaults
const BREF = 2 / (SOLIMP_DMAX * SOLREF_TC);

// cmdAt(t) -> command. Returns Float64Array q of length n, sampled before each step.
export function simulate(p, mode, cmdAt, n, q0 = 0, v0 = 0) {
  const M = p.armature + (p.loadInertia ?? 1e-5);
  const R = ((1 - SOLIMP_D0) / SOLIMP_D0) / M; // constraint regularizer, diag approx A = 1/M
  const q = new Float64Array(n);
  let x = q0, v = v0;
  for (let k = 0; k < n; k++) {
    q[k] = x;
    const c = cmdAt(k * DT - p.delay);
    let u = mode === 'position' ? p.kp * (c - x) - p.kv * v : c;
    const clamped = Math.abs(u) > p.tauMax;
    if (clamped) u = Math.sign(u) * p.tauMax;
    const fs = u - p.damping * v;
    let ff = 0;
    if (p.frictionloss > 0) {
      ff = (-BREF * v - fs / M) / (1 / M + R);
      ff = Math.max(-p.frictionloss, Math.min(p.frictionloss, ff));
    }
    const D = p.damping + (mode === 'position' && !clamped ? p.kv : 0);
    v += (DT * (fs + ff)) / (M + DT * D);
    x += DT * v;
  }
  return q;
}

// Linear interpolation over a sampled command, holding the ends.
export function interp(t, y) {
  const t0 = t[0], n = t.length, dt = (t[n - 1] - t0) / (n - 1);
  return tq => {
    const s = (tq - t0) / dt;
    if (s <= 0) return y[0];
    if (s >= n - 1) return y[n - 1];
    const i = Math.floor(s), f = s - i;
    return y[i] + f * (y[i + 1] - y[i]);
  };
}

// Savitzky-Golay first derivative (half-window m) of a uniformly sampled signal.
export function velocity(q, k, m = 8) {
  let s = 0, w = 0;
  for (let i = 1; i <= m; i++) {
    const a = Math.max(0, k - i), b = Math.min(q.length - 1, k + i);
    s += i * (q[b] - q[a]); w += 2 * i * i;
  }
  return s / (w * DT);
}

// Short-horizon prediction: restart the simulation from the measured state every `seg` samples.
// Long open-loop replays drift (a torque-driven joint is an integrator), which swamps the fit.
export function simulateSegments(p, mode, cmdAt, qMeas, seg = 500) {
  const n = qMeas.length, out = new Float64Array(n);
  for (let k0 = 0; k0 < n; k0 += seg) {
    const len = Math.min(seg, n - k0);
    const part = simulate(p, mode, t => cmdAt(t + k0 * DT), len, qMeas[k0], velocity(qMeas, k0));
    out.set(part, k0);
  }
  return out;
}
