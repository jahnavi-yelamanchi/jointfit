import { parseCsv } from './csv.js';
import { mjcf, randomization } from './export.js';

const $ = s => document.querySelector(s);
const state = { train: null, held: null, demo: null, worker: null };
const ROWS = [ // internal key, MJCF attribute, unit, display scale
  ['armature', '&lt;joint armature&gt;', 'kg·m²', 1], ['damping', '&lt;joint damping&gt;', 'N·m·s/rad', 1],
  ['frictionloss', '&lt;joint frictionloss&gt;', 'N·m', 1], ['kp', '&lt;position kp&gt;', 'N·m/rad', 1],
  ['kv', '&lt;position kv&gt;', 'N·m·s/rad', 1], ['tauMax', 'forcerange', 'N·m', 1], ['delay', 'command delay (env)', 'ms', 1000],
];
const fmt = x => (Math.abs(x) >= 1e4 || (Math.abs(x) < 1e-3 && x !== 0) ? x.toExponential(2) : +x.toPrecision(3)).toString();
const TRUTH_KEY = { tauMax: 'tau_max' };

function setStatus(msg, bad = false) { $('#status').textContent = msg; $('#status').classList.toggle('bad', bad); }

function load(kind, text, name) {
  try {
    state[kind] = parseCsv(text);
    const l = state[kind];
    const hz = (l.t.length - 1) / (l.t[l.t.length - 1] - l.t[0]);
    $(`#${kind}Name`).textContent = `${name}: ${l.t.length.toLocaleString()} rows, ${(l.t[l.t.length - 1] - l.t[0]).toFixed(1)} s @ ${hz.toFixed(0)} Hz`;
    $(`#drop${kind === 'train' ? 'Train' : 'Held'}`).classList.add('has');
    if (hz < 200) setStatus(`${name} is logged at ${hz.toFixed(0)} Hz. Fits are more reliable at 500 Hz or more.`, true);
    else setStatus('');
  } catch (e) { setStatus(`${name}: ${e.message}`, true); }
  $('#fitBtn').disabled = !state.train;
}

function syncMode() {
  const pos = $('#mode').value === 'position';
  $('#kpWrap').hidden = !pos;
  for (const el of document.querySelectorAll('.pos')) el.hidden = !pos;
}

function run() {
  const mode = $('#mode').value, kp = +$('#kp').value;
  if (mode === 'position' && !(kp > 0)) return setStatus('Enter the drive kp (Nm/rad) from your drive config. Position data alone only shows ratios to kp.', true);
  const baseline = {};
  let any = false;
  for (const el of document.querySelectorAll('#baseline input')) {
    if (el.value === '') continue;
    any = true;
    baseline[el.dataset.k] = el.dataset.k === 'delay' ? +el.value / 1000 : +el.value;
  }
  const base = any ? { armature: 0, damping: 0, frictionloss: 0, kv: 0, tauMax: 1e9, delay: 0, ...baseline } : null;
  state.worker?.terminate();
  state.worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
  $('#prog').hidden = false; $('#prog').value = 0; $('#fitBtn').disabled = true;
  setStatus('Fitting…');
  const t0 = performance.now();
  state.worker.onmessage = ({ data }) => {
    if (data.progress != null) { $('#prog').value = data.progress; return; }
    $('#prog').hidden = true; $('#fitBtn').disabled = false;
    if (data.error) return setStatus(data.error, true);
    setStatus(`Fitted in ${((performance.now() - t0) / 1000).toFixed(1)} s.`);
    render(data.result, mode);
  };
  state.worker.postMessage({ train: state.train, held: state.held, baseline: base,
    opts: { mode, known: mode === 'position' ? { kp } : {}, loadInertia: +$('#loadInertia').value || 1e-5 } });
}

function render(r, mode) {
  $('#results').hidden = false;
  document.body.classList.toggle('demo', !!state.demo);
  const range = Math.max(...r.q) - Math.min(...r.q);
  const cards = [
    [`${(r.rmse * 1000).toFixed(2)} mrad`, 'training prediction RMSE'],
    [`${(100 * r.rmse / range).toFixed(2)}%`, 'of motion range'],
    [`${(100 * r.vaf).toFixed(2)}%`, 'variance explained'],
  ];
  if (r.held) cards.push([`${(r.held.rmse * 1000).toFixed(2)} mrad`, 'held-out prediction RMSE']);
  $('#stats').innerHTML = cards.map(([b, s]) => `<div class="card"><b>${b}</b><small>${s}</small></div>`).join('');
  $('#warnings').innerHTML = r.warnings.map(w => `<li>${w}</li>`).join('');
  $('#ptable tbody').innerHTML = ROWS.filter(([k]) => r.params[k]).map(([k, attr, unit, sc]) => {
    const v = r.params[k], tv = state.demo?.truth[TRUTH_KEY[k] ?? k];
    return `<tr><td class="k">${attr} <small>${unit}</small></td><td class="num">${fmt(v.value * sc)}</td>
      <td class="num">${v.fitted ? `${(100 * (Math.exp(v.logSd) - 1)).toFixed(1)}%` : '<small>given</small>'}</td>
      <td class="num">${v.fitted ? `${fmt(v.range[0] * sc)} – ${fmt(v.range[1] * sc)}` : ''}</td>
      <td class="num demo-only">${tv == null ? '' : fmt(tv * sc)}</td></tr>`;
  }).join('');

  const x = Float64Array.from(r.t, t => t - r.t[0]);
  plot($('#plotTrain'), x, [
    { y: r.cmd, color: '--s3', label: mode === 'position' ? 'command (rad)' : 'command (N·m)', dash: true, own: mode === 'torque' },
    { y: r.q, color: '--s1', label: 'measured q', width: 2 },
    { y: r.qFit, color: '--s2', label: 'fitted model' },
  ], 'rad');
  plot($('#plotRes'), x, [{ y: Float64Array.from(r.q, (q, i) => (q - r.qFit[i]) * 1000), color: '--s2', label: 'residual (mrad)' }], 'mrad');

  $('#heldWrap').hidden = !r.held;
  if (r.held) {
    const hx = Float64Array.from(r.held.t, t => t - r.held.t[0]);
    const series = [{ y: r.held.q, color: '--s1', label: 'measured q', width: 2 }, { y: r.held.qSeg, color: '--s2', label: 'fitted model' }];
    if (r.base) series.push({ y: r.base.qSeg, color: '--s3', label: 'current sim params' });
    plot($('#plotHeld'), hx, series, 'rad');
    $('#heldStats').textContent = `0.5 s prediction RMSE on a motion the fit never saw: ${(r.held.rmse * 1000).toFixed(2)} mrad` +
      (r.base ? ` with fitted params vs ${(r.base.rmse * 1000).toFixed(2)} mrad with your current params (${(r.base.rmse / r.held.rmse).toFixed(1)}× worse).` : '.') +
      (mode === 'position' ? ` Full open-loop replay: ${(r.held.rmseFull * 1000).toFixed(2)} mrad.` : '');
  }
  $('#mjcfOut').textContent = mjcf(r.p, mode, $('#joint').value || 'joint1');
  const dr = randomization(r.params);
  if (dr.delay) dr.delay_ms = dr.delay.map(v => +(v * 1000).toPrecision(3)), delete dr.delay;
  $('#drOut').textContent = JSON.stringify(dr, null, 2).replace(/\[\s+([^\]]+?)\s+\]/g, (_, s) => `[${s.replace(/\s+/g, ' ')}]`);
}

function plot(cv, x, series, unit) {
  const css = getComputedStyle(document.documentElement), col = k => css.getPropertyValue(k).trim();
  const dpr = devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight;
  cv.width = W * dpr; cv.height = H * dpr;
  const g = cv.getContext('2d');
  g.scale(dpr, dpr);
  const m = { l: 56, r: 12, t: 26, b: 24 };
  const ext = s => { let a = Infinity, b = -Infinity; for (const v of s.y) if (Number.isFinite(v)) { a = Math.min(a, v); b = Math.max(b, v); } return [a, b]; };
  let [y0, y1] = series.filter(s => !s.own).map(ext).reduce(([a, b], [c, d]) => [Math.min(a, c), Math.max(b, d)], [Infinity, -Infinity]);
  if (y0 === y1) { y0 -= 1; y1 += 1; }
  const pad = (y1 - y0) * 0.06; y0 -= pad; y1 += pad;
  const x0 = x[0], x1 = x[x.length - 1];
  const X = v => m.l + ((v - x0) / (x1 - x0)) * (W - m.l - m.r);
  g.font = '11px ui-monospace, Menlo, monospace';
  g.strokeStyle = col('--grid'); g.fillStyle = col('--muted'); g.lineWidth = 1;
  g.textAlign = 'right'; g.textBaseline = 'middle';
  const Y0 = v => H - m.b - ((v - y0) / (y1 - y0)) * (H - m.t - m.b);
  for (const v of ticks(y0, y1, 4)) { g.beginPath(); g.moveTo(m.l, Y0(v)); g.lineTo(W - m.r, Y0(v)); g.stroke(); g.fillText(String(v), m.l - 6, Y0(v)); }
  g.textAlign = 'center'; g.textBaseline = 'top';
  for (const v of ticks(x0, x1, Math.max(3, Math.floor(W / 100)))) g.fillText(`${v}s`, X(v), H - m.b + 5);
  let lx = m.l;
  g.textAlign = 'left'; g.textBaseline = 'middle';
  for (const s of series) {
    const [a, b] = s.own ? ext(s) : [y0, y1];
    const Y = v => H - m.b - ((v - a) / (b - a || 1)) * (H - m.t - m.b);
    g.strokeStyle = col(s.color); g.lineWidth = s.width ?? 1.2; g.setLineDash(s.dash ? [4, 3] : []);
    g.beginPath();
    const step = Math.max(1, Math.floor(x.length / (W * 2)));
    for (let i = 0; i < x.length; i += step) (i ? g.lineTo : g.moveTo).call(g, X(x[i]), Y(s.y[i]));
    g.stroke(); g.setLineDash([]);
    g.fillStyle = col(s.color); g.fillRect(lx, 9, 12, 3);
    g.fillStyle = col('--muted'); g.fillText(s.label + (s.own ? ' (own scale)' : ''), lx + 16, 11);
    lx += g.measureText(s.label + (s.own ? ' (own scale)' : '')).width + 34;
  }
  g.fillText(unit, 4, 11);
}

function ticks(a, b, n) {
  const raw = (b - a) / n, mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map(k => k * mag).find(v => v >= raw);
  const dp = Math.max(0, -Math.floor(Math.log10(step)));
  const out = [];
  for (let k = Math.ceil(a / step); k * step <= b + 1e-12; k++) out.push(+(k * step).toFixed(dp));
  return out;
}

// wiring
const read = (file, kind) => file.text().then(t => load(kind, t, file.name));
$('#trainFile').addEventListener('change', e => e.target.files[0] && read(e.target.files[0], 'train'));
$('#heldFile').addEventListener('change', e => e.target.files[0] && read(e.target.files[0], 'held'));
for (const [id, kind] of [['#dropTrain', 'train'], ['#dropHeld', 'held']]) {
  const el = $(id);
  el.addEventListener('dragover', e => { e.preventDefault(); el.classList.add('over'); });
  el.addEventListener('dragleave', () => el.classList.remove('over'));
  el.addEventListener('drop', e => { e.preventDefault(); el.classList.remove('over'); e.dataTransfer.files[0] && read(e.dataTransfer.files[0], kind); });
}
$('#mode').addEventListener('change', syncMode);
$('#fitBtn').addEventListener('click', run);
$('#demo').addEventListener('click', async () => {
  setStatus('Loading demo…');
  const [train, held, meta] = await Promise.all(['train.csv', 'heldout.csv', 'demo.json'].map(f => fetch(`examples/${f}`).then(r => (f.endsWith('json') ? r.json() : r.text()))));
  state.demo = meta;
  $('#mode').value = meta.mode; $('#kp').value = meta.kp; $('#joint').value = meta.joint; syncMode();
  load('train', train, 'demo train.csv'); load('held', held, 'demo heldout.csv');
  for (const [k, v] of Object.entries({ armature: 0.05, damping: 0.1, frictionloss: 0.5, kv: 2, tauMax: 40 })) $(`#baseline [data-k=${k}]`).value = v;
  $('details').open = true;
  run();
});
for (const b of document.querySelectorAll('[data-copy]')) {
  b.addEventListener('click', async () => {
    await navigator.clipboard.writeText($(`#${b.dataset.copy}`).textContent);
    b.textContent = 'Copied'; setTimeout(() => (b.textContent = 'Copy'), 1500);
  });
}
syncMode();

fetch('eval/results.json').then(r => r.json()).then(e => {
  const pct = x => `${(100 * x).toFixed(1)}%`;
  $('#evalFooter').innerHTML = `Eval on ${e.actuators} simulated actuators (MuJoCo ${e.mujoco}, with cogging, Stribeck friction, 14-bit encoder and noise the model doesn't have).
    Median errors: inertia ${pct(e.armature_med_rel_err)}, total damping ${pct(e.damping_total_med_rel_err)}, friction ${pct(e.frictionloss_med_rel_err)},
    torque limit ${pct(e.tau_max_med_rel_err)}, delay ${e.delay_med_abs_err_ms.toFixed(2)} ms. Held-out error is ${e.heldout_fit_over_oracle_med.toFixed(2)}× that of the true parameters and
    ${e.heldout_fit_over_nominal_med.toFixed(2)}× that of a hand-tuned guess. Randomization ranges contain the true value ${pct(e.dr_range_coverage)} of the time. <a href="eval/results.json">Raw results</a>.`;
}).catch(() => {});
