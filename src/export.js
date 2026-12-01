// Fitted parameters -> MJCF snippet and a domain-randomization config.
const g = x => +x.toPrecision(4);

export function mjcf(p, mode, joint = 'joint1') {
  const act = mode === 'position'
    ? `<position name="${joint}_act" joint="${joint}" kp="${g(p.kp)}" kv="${g(p.kv)}" forcelimited="true" forcerange="${-g(p.tauMax)} ${g(p.tauMax)}"/>`
    : `<motor name="${joint}_act" joint="${joint}"${p.tauMax < 1e8 ? ` forcelimited="true" forcerange="${-g(p.tauMax)} ${g(p.tauMax)}"` : ''}/>`;
  return `<!-- jointfit: armature is the rotor-side inertia; keep your link's own <inertial>.
     Command delay ${g(p.delay * 1000)} ms is not an MJCF attribute: apply it in your env (buffer actions). -->
<joint name="${joint}" armature="${g(p.armature)}" damping="${g(p.damping)}" frictionloss="${g(p.frictionloss)}"/>
<actuator>
  ${act}
</actuator>`;
}

export function randomization(params) {
  return Object.fromEntries(Object.entries(params).filter(([, v]) => v.fitted).map(([k, v]) => [k, v.range.map(g)]));
}
