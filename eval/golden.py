# /// script
# requires-python = ">=3.10"
# dependencies = ["mujoco>=3.2", "numpy"]
# ///
"""Reference trajectories from real MuJoCo for test/model.test.js (JS simulator must match to ~1e-9 rad)."""
import json, pathlib
import mujoco, numpy as np
import mj

CASES = [
    ("position", dict(armature=0.02, damping=0.3, frictionloss=0.4, kp=40, kv=0.8, tau_max=6, delay=0.008), 0.6),
    ("position", dict(armature=0.2, damping=1.0, frictionloss=1.5, kp=120, kv=3, tau_max=20, delay=0.0), 0.6),
    ("position", dict(armature=0.005, damping=0.02, frictionloss=0.05, kp=8, kv=0.1, tau_max=2, delay=0.02), 0.6),
    ("torque", dict(armature=0.05, damping=0.2, frictionloss=0.3, kp=0, kv=0, tau_max=5, delay=0.005), 2.5),
    ("torque", dict(armature=0.01, damping=0.0, frictionloss=0.0, kp=0, kv=0, tau_max=1.0, delay=0.0), 2.5),
]


def cmd(t, a):  # same formula in test/model.test.js
    return a * np.sin(2 * np.pi * (0.5 * t + 1.5 * t * t)) if t < 1.2 else (a if int(t / 0.3) % 2 == 0 else -a)


out = []
for mode, p, a in CASES:
    m = mujoco.MjModel.from_xml_string(mj.model_xml(p, mode))
    d = mujoco.MjData(m)
    q = []
    for k in range(2000):
        d.ctrl[0] = cmd(k * mj.DT - p["delay"], a) if k * mj.DT - p["delay"] >= 0 else cmd(0, a)
        q.append(d.qpos[0])
        mujoco.mj_step(m, d)
    out.append(dict(mode=mode, p=p, amp=a, q=q[::10]))
pathlib.Path(__file__).parents[1].joinpath("test", "golden.json").write_text(
    json.dumps(dict(mujoco=mujoco.__version__, cases=out)) + "\n")
