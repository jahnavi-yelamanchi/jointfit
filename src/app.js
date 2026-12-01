import { parseCsv } from './csv.js';
import { mjcf, randomization } from './export.js';

const $ = s => document.querySelector(s);
const state = { mode: 'position', train: null, held: null, example: null, result: null, view: 'held' };
const fmt = x => (Math.abs(x) >= 1e4 || (Math.abs(x) < 1e-3 && x !== 0) ? x.toExponential(2) : String(+x.toPrecision(3)));
const pm = v => (v.fitted ? `±${(100 * (Math.exp(v.logSd) - 1)).toFixed(v.logSd < 0.01 ? 1 : 0)}%` : 'given');
// Plain names first; the MuJoCo attribute is secondary.
const PARAMS = [
  ['armature', 'Inertia', 'kg·m²', 1, '<joint armature>'], ['frictionloss', 'Friction', 'N·m', 1, '<joint frictionloss>'],
  ['damping', 'Damping', 'N·m·s/rad', 1, '<joint damping>'], ['kv', 'Drive damping', 'N·m·s/rad', 1, '<position kv>'],
  ['tauMax', 'Torque limit', 'N·m', 1, 'forcerange'], ['delay', 'Delay', 'ms', 1000, 'apply in your env'],
  ['kp', 'Drive stiffness kp', 'N·m/rad', 1, '<position kp>'],
];
const TRUTH_KEY = { tauMax: 'tau_max' };
const deg = rad => `${(rad * 180 / Math.PI).toFixed(2)}°`;
const esc = s => String(s).replace(/[&<>"]/g, c => `&${{ '&': 'amp', '<': 'lt', '>': 'gt', '"': 'quot' }[c]};`);

function setStatus(msg, bad = false) { $('#status').textContent = msg; $('#status').style.color = bad ? 'var(--red)' : ''; }

function setMode(mode) {
  state.mode = mode;
  for (const b of document.querySelectorAll('[data-mode]')) b.setAttribute('aria-pressed', b.dataset.mode === mode);
  $('#kpField').hidden = mode !== 'position';
  for (const el of document.querySelectorAll('.pos')) el.hidden = mode !== 'position';
  ready();
}

function ready() { $('#fitBtn').disabled = !state.train || (state.mode === 'position' && !(+$('#kp').value > 0)); }

function load(kind, text, name) {
  try {
    const l = (state[kind] = parseCsv(text));
    const T = l.t[l.t.length - 1] - l.t[0], hz = (l.t.length - 1) / T;
    if (kind === 'train') {
      $('#trainLabel').textContent = name;
      $('#trainSub').textContent = `${T.toFixed(1)} s at ${Math.round(hz)} Hz`;
      $('#dropTrain').classList.add('has');
    } else {
      $('#heldLabel').textContent = `Check against: ${name} (${T.toFixed(1)} s)`;
      $('#dropHeld').classList.add('has');
    }
    setStatus(hz < 200 ? `Logged at ${Math.round(hz)} Hz. 500 Hz or more gives a better fit.` : '', hz < 200);
  } catch (e) { setStatus(`${name}: ${e.message}`, true); }
  ready();
}

function baseline() {
  const b = {};
  for (const el of document.querySelectorAll('#baseline input')) if (el.value !== '') b[el.dataset.k] = el.dataset.k === 'delay' ? +el.value / 1000 : +el.value;
  return Object.keys(b).length ? { armature: 0, damping: 0, frictionloss: 0, kv: 0, tauMax: 1e9, delay: 0, ...b } : null;
}

function run() {
  const kp = +$('#kp').value;
  state.worker?.terminate();
  state.worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
  $('#prog').hidden = false; $('#prog').value = 0; $('#fitBtn').disabled = true;
  setStatus('Fitting…');
  state.worker.onmessage = ({ data }) => {
    if (data.progress != null) { $('#prog').value = data.progress; return; }
    $('#prog').hidden = true; ready();
    if (data.error) return setStatus(data.error, true);
    setStatus('');
    state.result = data.result;
    state.view = data.result.held ? 'held' : 'train';
    render();
  };
  state.worker.postMessage({ train: state.train, held: state.held, baseline: baseline(),
    opts: { mode: state.mode, known: state.mode === 'position' ? { kp } : {}, loadInertia: +$('#loadInertia').value || 1e-5 } });
}

function render() {
  const r = state.result, mode = r.mode;
  $('#start').hidden = true; $('#results').hidden = false; scrollTo(0, 0);
  $('#fileName').textContent = `${$('#trainLabel').textContent}${r.held ? ` · checked against ${$('#heldLabel').textContent.replace('Check against: ', '')}` : ''}`;
  const span = Math.max(...r.q) - Math.min(...r.q);
  const err = r.held ? r.held.rmse : r.rmse, pct = (100 * err) / span;
  const good = pct < 2;
  $('#verdict').innerHTML = `<span class="badge" style="background:var(${good ? '--dot-green' : '--dot-orange'})">${good ? '✓' : '!'}</span><div>
    <div class="big">Simulation matches the real joint within ${deg(err)}</div>
    <p>That's ${pct.toFixed(2)}% of its range of motion, ${r.held ? 'on a motion the fit never saw' : 'on the training log. Add a second log to check on unseen motion'}.${r.base ? ` With your current parameters it's off by ${deg(r.base.rmse)}, ${(r.base.rmse / r.held.rmse).toFixed(0)}× worse.` : ''}</p></div>`;
  const truth = state.example?.truth;
  $('#tiles').innerHTML = PARAMS.filter(([k]) => r.params[k]?.fitted).map(([k, label, unit, sc]) => {
    const v = r.params[k];
    return `<div class="tile"><div class="k">${label}</div><div class="v">${fmt(v.value * sc)} <small>${unit}</small></div>
      <div class="pm">${pm(v)}${truth ? ` · true ${fmt(truth[TRUTH_KEY[k] ?? k] * sc)}` : ''}</div></div>`;
  }).join('');
  $('#notes').hidden = !r.warnings.length;
  $('#notes').innerHTML = r.warnings.map(w => `<li>${esc(w)}</li>`).join('');
  for (const b of document.querySelectorAll('[data-view]')) { b.setAttribute('aria-pressed', b.dataset.view === state.view); b.hidden = b.dataset.view === 'held' && !r.held; }
  draw();
  $('#mjcfOut').textContent = mjcf(r.p, mode, $('#joint').value || 'joint1');
  const dr = randomization(r.params);
  if (dr.delay) { dr.delay_ms = dr.delay.map(v => +(v * 1000).toPrecision(3)); delete dr.delay; }
  $('#drOut').textContent = JSON.stringify(dr, null, 2).replace(/\[\s+([^\]]+?)\s+\]/g, (_, s) => `[${s.replace(/\s+/g, ' ')}]`);
  document.querySelector('.truth').hidden = !truth;
  $('#ptable tbody').innerHTML = PARAMS.filter(([k]) => r.params[k]).map(([k, label, unit, sc, attr]) => {
    const v = r.params[k];
    return `<tr><td>${label} <span class="muted small">${esc(attr)}, ${unit}</span></td><td class="num">${fmt(v.value * sc)}</td><td class="num">${pm(v)}</td>
      <td class="num">${v.fitted ? `${fmt(v.range[0] * sc)} – ${fmt(v.range[1] * sc)}` : ''}</td>${truth ? `<td class="num">${fmt(truth[TRUTH_KEY[k] ?? k] * sc)}</td>` : ''}</tr>`;
  }).join('');
}

function draw() {
  const r = state.result;
  const d = state.view === 'held' ? { t: r.held.t, q: r.held.q, sim: r.held.qSeg, base: r.base?.qSeg } : { t: r.t, q: r.q, sim: r.qFit };
  const x = Float64Array.from(d.t, t => t - d.t[0]);
  const series = [{ y: d.q, color: '--gray', label: 'Real joint', width: 3 }, { y: d.sim, color: '--tint', label: 'Simulation', width: 1.5 }];
  if (d.base) series.push({ y: d.base, color: '--dot-orange', label: 'Your current params', width: 1.2 });
  $('#legend').innerHTML = series.map(s => `<span><span class="sw" style="background:var(${s.color})"></span>${s.label}</span>`).join('');
  plot($('#plot'), x, series);
}

function plot(cv, x, series) {
  const css = getComputedStyle(document.documentElement), col = k => css.getPropertyValue(k).trim();
  const dpr = devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight;
  cv.width = W * dpr; cv.height = H * dpr;
  const g = cv.getContext('2d');
  g.scale(dpr, dpr);
  const m = { l: 44, r: 8, t: 14, b: 24 };
  let y0 = Infinity, y1 = -Infinity;
  for (const s of series.slice(0, 2)) for (const v of s.y) if (Number.isFinite(v)) { y0 = Math.min(y0, v); y1 = Math.max(y1, v); }
  const pad = (y1 - y0) * 0.08 || 1; y0 -= pad; y1 += pad;
  const x0 = x[0], x1 = x[x.length - 1];
  const X = v => m.l + ((v - x0) / (x1 - x0)) * (W - m.l - m.r), Y = v => H - m.b - ((v - y0) / (y1 - y0)) * (H - m.t - m.b);
  g.font = '12px -apple-system, system-ui, sans-serif'; g.fillStyle = col('--muted'); g.strokeStyle = col('--grid'); g.lineWidth = 1;
  g.textAlign = 'right'; g.textBaseline = 'middle';
  for (const v of ticks(y0, y1, 4)) { g.beginPath(); g.moveTo(m.l, Y(v)); g.lineTo(W - m.r, Y(v)); g.stroke(); g.fillText(String(v), m.l - 8, Y(v)); }
  g.textAlign = 'center'; g.textBaseline = 'top';
  for (const v of ticks(x0, x1, Math.max(3, Math.floor(W / 110)))) g.fillText(`${v} s`, X(v), H - m.b + 6);
  g.textAlign = 'left'; g.fillText('rad', 2, 0);
  g.save(); g.beginPath(); g.rect(m.l, m.t, W - m.l - m.r, H - m.t - m.b); g.clip();
  g.lineJoin = 'round';
  for (const s of series) {
    g.strokeStyle = col(s.color); g.lineWidth = s.width; g.beginPath();
    const step = Math.max(1, Math.floor(x.length / (W * 2)));
    for (let i = 0; i < x.length; i += step) (i ? g.lineTo : g.moveTo).call(g, X(x[i]), Y(Math.max(y0, Math.min(y1, s.y[i]))));
    g.stroke();
  }
  g.restore();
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
addEventListener('dragover', e => e.preventDefault());
addEventListener('drop', e => e.preventDefault());
for (const b of document.querySelectorAll('[data-mode]')) b.addEventListener('click', () => setMode(b.dataset.mode));
for (const b of document.querySelectorAll('[data-view]')) b.addEventListener('click', () => { state.view = b.dataset.view; render(); });
$('#kp').addEventListener('input', ready);
$('#fitBtn').addEventListener('click', run);
$('#again').addEventListener('click', () => { $('#results').hidden = true; $('#start').hidden = false; scrollTo(0, 0); });
for (const b of document.querySelectorAll('[data-example]')) {
  b.addEventListener('click', async () => {
    const ex = b.dataset.example;
    setStatus('Loading example…');
    const [train, held, meta] = await Promise.all([`${ex}_train.csv`, `${ex}_heldout.csv`, `${ex}.json`].map(f => fetch(`examples/${f}`).then(r => (f.endsWith('json') ? r.json() : r.text()))));
    state.example = meta;
    setMode(meta.mode);
    if (meta.kp) $('#kp').value = meta.kp;
    $('#joint').value = meta.joint;
    load('train', train, `${ex}_train.csv`);
    load('held', held, `${ex}_heldout.csv`);
    for (const el of document.querySelectorAll('#baseline input')) el.value = '';
    if (ex === 'knee') for (const [k, v] of Object.entries({ armature: 0.05, damping: 0.1, frictionloss: 0.5, kv: 2, tauMax: 40 })) $(`#baseline [data-k=${k}]`).value = v;
    run();
  });
}
for (const b of document.querySelectorAll('[data-copy]')) {
  b.addEventListener('click', async () => {
    await navigator.clipboard.writeText($(`#${b.dataset.copy}`).textContent);
    b.textContent = 'Copied'; setTimeout(() => (b.textContent = 'Copy'), 1500);
  });
}
addEventListener('resize', () => state.result && draw());
setMode('position');

fetch('eval/results.json').then(r => r.json()).then(e => {
  const p = x => `${(x * 100).toFixed(1)}%`;
  $('#evalFooter').innerHTML = `Tested on ${e.actuators} simulated actuators with effects the model doesn't include (cogging, Stribeck friction, encoder noise):
    median error ${p(e.armature_med_rel_err)} inertia, ${p(e.frictionloss_med_rel_err)} friction, ${e.delay_med_abs_err_ms.toFixed(2)} ms delay. On unseen motion the fit is as good as knowing the true values (${e.heldout_fit_over_oracle_med.toFixed(2)}×).
    <a href="https://github.com/jahnavi-yelamanchi/jointfit">Source and evals</a>.`;
}).catch(() => {});
