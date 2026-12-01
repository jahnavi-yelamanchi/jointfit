// CSV log -> {t, cmd, q}. Header names are matched loosely: time/t/stamp, cmd/command/target/setpoint/effort_cmd, q/pos/position.
const PICK = {
  t: /^(t|time|stamp|timestamp|t_s|time_s)$/i,
  cmd: /^(cmd|command|target|setpoint|q_cmd|pos_cmd|position_cmd|tau_cmd|effort_cmd|u)$/i,
  q: /^(q|pos|position|q_meas|angle|joint_pos)$/i,
};

export function parseCsv(text) {
  const lines = text.trim().split(/\r?\n/).filter(l => l.trim() && !l.startsWith('#'));
  const head = lines[0].split(/[,;\t]/).map(s => s.trim());
  const col = {};
  for (const [k, re] of Object.entries(PICK)) col[k] = head.findIndex(h => re.test(h));
  const missing = Object.keys(col).filter(k => col[k] < 0);
  if (missing.length) throw new Error(`CSV needs columns for ${missing.join(', ')}. Found: ${head.join(', ')}. Expected e.g. "t,cmd,q".`);
  const n = lines.length - 1, out = { t: new Float64Array(n), cmd: new Float64Array(n), q: new Float64Array(n) };
  let m = 0;
  for (let i = 1; i < lines.length; i++) {
    const f = lines[i].split(/[,;\t]/);
    const row = { t: +f[col.t], cmd: +f[col.cmd], q: +f[col.q] };
    if (!Number.isFinite(row.t) || !Number.isFinite(row.cmd) || !Number.isFinite(row.q)) continue;
    if (m && row.t <= out.t[m - 1]) continue; // drop duplicate / out-of-order stamps
    out.t[m] = row.t; out.cmd[m] = row.cmd; out.q[m] = row.q; m++;
  }
  if (m < 100) throw new Error(`Only ${m} usable rows; need at least 100 (≥1 s at 100 Hz).`);
  return { t: out.t.slice(0, m), cmd: out.cmd.slice(0, m), q: out.q.slice(0, m) };
}
