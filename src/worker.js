import { fit, replay } from './fit.js';

onmessage = ({ data: { train, held, opts, baseline } }) => {
  try {
    const r = fit(train, { ...opts, onProgress: x => postMessage({ progress: x }) });
    const h = held && replay(r.p, opts.mode, held);
    const b = held && baseline && replay({ kp: r.p.kp, loadInertia: r.p.loadInertia, ...baseline }, opts.mode, held);
    postMessage({ result: { ...r, held: h, base: b } });
  } catch (e) {
    postMessage({ error: e.message });
  }
};
