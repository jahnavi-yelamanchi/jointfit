// End-to-end check: fit the CSV written by the ROS 2 bench and compare with the fake joint's configured params.
// usage: node ros2/check.js ros2/out/bench_train.csv
import { readFileSync } from 'node:fs';
import { parseCsv } from '../src/csv.js';
import { fit } from '../src/fit.js';

const truth = Object.fromEntries(readFileSync(new URL('./jointfit_bench/config/fake_joint.yaml', import.meta.url), 'utf8')
  .split('\n').map(l => l.match(/^\s+(\w+):\s*([-\d.]+)\s*$/)).filter(Boolean).map(([, k, v]) => [k, +v]));
const r = fit(parseCsv(readFileSync(process.argv[2], 'utf8')), { mode: 'position', known: { kp: truth.kp } });
const checks = [ // [name, fitted, true, tolerance]: ROS transport adds latency and timestamp jitter on top of the fake joint
  ['armature', r.p.armature, truth.armature, 0.1], ['damping+kv', r.p.damping + r.p.kv, truth.damping + truth.kv, 0.1],
  ['frictionloss', r.p.frictionloss, truth.frictionloss, 0.15], ['tau_max', r.p.tauMax, truth.tau_max, 0.1],
];
let bad = 0;
for (const [k, f, t, tol] of checks) {
  const e = Math.abs(f / t - 1);
  console.log(`${k.padEnd(13)} fitted ${f.toPrecision(4).padStart(8)}  true ${String(t).padStart(6)}  err ${(100 * e).toFixed(1)}%${e > tol ? '  FAIL' : ''}`);
  bad += e > tol;
}
const extra = (r.p.delay - truth.delay) * 1000;
console.log(`delay         fitted ${(r.p.delay * 1000).toFixed(2)} ms, configured ${truth.delay * 1000} ms (+${extra.toFixed(2)} ms ROS transport)${extra < -1 || extra > 6 ? '  FAIL' : ''}`);
bad += extra < -1 || extra > 6;
console.log(`rmse ${(r.rmse * 1000).toFixed(3)} mrad, ${r.warnings.length} warnings`);
process.exit(bad ? 1 : 0);
