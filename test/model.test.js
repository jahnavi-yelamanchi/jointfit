import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { simulate, DT } from '../src/model.js';
import { fit, replay } from '../src/fit.js';
import { parseCsv } from '../src/csv.js';
import { mjcf } from '../src/export.js';

const cmd = a => t => (t < 0 ? cmd(a)(0) : t < 1.2 ? a * Math.sin(2 * Math.PI * (0.5 * t + 1.5 * t * t)) : Math.floor(t / 0.3) % 2 === 0 ? a : -a);

test('JS simulator reproduces MuJoCo step for step', () => {
  const g = JSON.parse(readFileSync(new URL('./golden.json', import.meta.url)));
  for (const c of g.cases) {
    const q = simulate({ ...c.p, tauMax: c.p.tau_max }, c.mode, cmd(c.amp), 2000);
    const err = Math.max(...c.q.map((x, i) => Math.abs(x - q[i * 10])));
    assert.ok(err < 1e-9, `${c.mode} ${JSON.stringify(c.p)}: max err ${err} vs MuJoCo ${g.mujoco}`);
  }
});

test('noise-free data: fit recovers parameters', () => {
  const truth = { armature: 0.04, damping: 0.15, frictionloss: 0.5, kp: 60, kv: 1.2, tauMax: 12, delay: 0.007, loadInertia: 1e-5 };
  const n = 6000, c = t => (t < 3 ? 0.5 * Math.sin(2 * Math.PI * (0.3 * t + 0.8 * t * t)) : Math.floor(t / 0.5) % 2 ? 0.5 : -0.5);
  const q = simulate(truth, 'position', c, n);
  const t = Float64Array.from({ length: n }, (_, k) => k * DT);
  const r = fit({ t, cmd: t.map(c), q }, { mode: 'position', known: { kp: 60 } });
  for (const k of ['armature', 'frictionloss', 'tauMax', 'delay']) {
    assert.ok(Math.abs(r.p[k] / truth[k] - 1) < 0.02, `${k}: ${r.p[k]} vs ${truth[k]}`);
  }
  assert.ok(Math.abs((r.p.damping + r.p.kv) / (truth.damping + truth.kv) - 1) < 0.02);
  const log = { t, cmd: t.map(c), q };
  assert.ok(replay(r.p, 'position', log).rmse <= replay(truth, 'position', log).rmse * 1.01); // floor: velocity estimate at segment restarts
});

test('CSV parser: loose headers, junk rows, missing columns', () => {
  const rows = Array.from({ length: 150 }, (_, i) => `${i / 100};${Math.sin(i / 10)};${Math.cos(i / 10)}`);
  const log = parseCsv(['time;position_cmd;joint_pos', ...rows, 'nan;1;2', '0.5;1;2'].join('\n'));
  assert.equal(log.t.length, 150);
  assert.throws(() => parseCsv('t,foo,q\n0,1,2'), /cmd/);
});

test('MJCF export round-trips the numbers', () => {
  const x = mjcf({ armature: 0.04, damping: 0.15, frictionloss: 0.5, kp: 60, kv: 1.2, tauMax: 12, delay: 0.007 }, 'position', 'joint1');
  for (const s of ['armature="0.04"', 'damping="0.15"', 'frictionloss="0.5"', 'kp="60"', 'kv="1.2"', 'forcerange="-12 12"', 'joint="joint1"']) assert.ok(x.includes(s), s);
});
