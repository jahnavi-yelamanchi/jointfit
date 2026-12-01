"""Ground-truth MuJoCo actuator: the 'hardware' for evals and the replay target for exported params."""
import mujoco
import numpy as np

DT = 0.001


def model_xml(p, mode):
    lim = f'forcelimited="true" forcerange="{-p["tau_max"]} {p["tau_max"]}"'
    act = (f'<position joint="j" kp="{p["kp"]}" kv="{p["kv"]}" {lim}/>' if mode == "position"
           else f'<motor joint="j" {lim}/>')
    return f"""<mujoco>
  <option timestep="{DT}" integrator="implicitfast" gravity="0 0 0"/>
  <worldbody><body name="load">
    <joint name="j" type="hinge" axis="0 0 1" armature="{p["armature"]}" damping="{p["damping"]}" frictionloss="{p["frictionloss"]}"/>
    <inertial pos="0 0 0" mass="1" diaginertia="1e-5 1e-5 {p.get("load_inertia", 1e-5)}"/>
  </body></worldbody>
  <actuator>{act}</actuator>
</mujoco>"""


def simulate(p, mode, t_cmd, cmd, unmodeled=None, q0=0.0):
    """Returns (t, q, qd, actuator_force) every step; ctrl at time t is cmd(t - delay).
    unmodeled: cogging + Stribeck torques MuJoCo's joint model cannot represent (the sim-to-real residue)."""
    u = unmodeled or {}
    m = mujoco.MjModel.from_xml_string(model_xml(p, mode))
    d = mujoco.MjData(m)
    d.qpos[0] = q0
    n = len(t_cmd)
    out = np.zeros((n, 4))
    for k in range(n):
        d.ctrl[0] = np.interp(d.time - p.get("delay", 0.0), t_cmd, cmd)
        v = d.qvel[0]
        d.qfrc_applied[0] = (u.get("cog_amp", 0) * np.sin(u.get("cog_n", 0) * d.qpos[0])
                             - u.get("stribeck", 0) * np.tanh(v / 0.002) * np.exp(-(v / 0.05) ** 2))
        mujoco.mj_forward(m, d)
        out[k] = (d.time, d.qpos[0], v, d.actuator_force[0])
        mujoco.mj_step(m, d)
    return out


def velocity(q, k, m=8):
    """Savitzky-Golay first derivative; identical to src/model.js velocity()."""
    n = len(q)
    s = sum(i * (q[min(n - 1, k + i)] - q[max(0, k - i)]) for i in range(1, m + 1))
    return s / (sum(2 * i * i for i in range(1, m + 1)) * DT)


def predict_segments(p, mode, t, cmd, q_meas, seg=500):
    """0.5 s-horizon prediction in MuJoCo: restart from the measured state every `seg` steps (as src/model.js)."""
    m = mujoco.MjModel.from_xml_string(model_xml(p, mode))
    d = mujoco.MjData(m)
    out = np.zeros(len(t))
    for k0 in range(0, len(t), seg):
        mujoco.mj_resetData(m, d)
        d.qpos[0], d.qvel[0] = q_meas[k0], velocity(q_meas, k0)
        for k in range(k0, min(k0 + seg, len(t))):
            d.ctrl[0] = np.interp((k - k0) * DT + t[k0] - t[0] - p.get("delay", 0.0), t - t[0], cmd)
            out[k] = d.qpos[0]
            mujoco.mj_step(m, d)
    return out
