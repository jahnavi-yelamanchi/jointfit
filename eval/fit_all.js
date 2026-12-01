// Fit every generated train log; write eval/out/fitted.json.
import { readFileSync, writeFileSync } from 'node:fs';
import { parseCsv } from '../src/csv.js';
import { fit, replay } from '../src/fit.js';

const dir = new URL('./out/', import.meta.url);
const truth = JSON.parse(readFileSync(new URL('truth.json', dir)));
const out = [];
for (const rec of truth) {
  const log = parseCsv(readFileSync(new URL(`${rec.id}_train.csv`, dir), 'utf8'));
  const t0 = performance.now();
  const r = fit(log, { mode: rec.mode, known: rec.mode === 'position' ? { kp: rec.params.kp } : {} });
  const ms = performance.now() - t0;
  const held = replay(r.p, rec.mode, parseCsv(readFileSync(new URL(`${rec.id}_heldout.csv`, dir), 'utf8')));
  out.push({ id: rec.id, ms, rmse: r.rmse, heldoutRmseJs: held.rmse, vaf: r.vaf, tauCorr: r.tauCorr, warnings: r.warnings,
    params: Object.fromEntries(Object.entries(r.params).map(([k, v]) => [k, { value: v.value, range: v.range ?? null, logSd: v.logSd ?? null }])) });
  if (process.env.VERBOSE) console.log(rec.id, rec.mode, ms.toFixed(0) + 'ms', 'rmse', r.rmse.toExponential(2),
    Object.entries(r.params).filter(([, v]) => v.fitted).map(([k, v]) => `${k} ${v.value.toPrecision(3)}/${(rec.params[k === 'tauMax' ? 'tau_max' : k]).toPrecision(3)}`).join('  '));
}
writeFileSync(new URL('fitted.json', dir), JSON.stringify(out, null, 1));
console.log(`fitted ${out.length} logs, median ${out.map(o => o.ms).sort((a, b) => a - b)[out.length >> 1].toFixed(0)} ms each`);
