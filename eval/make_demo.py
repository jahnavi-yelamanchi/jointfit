# /// script
# requires-python = ">=3.10"
# dependencies = ["mujoco>=3.2", "numpy"]
# ///
"""examples/: a prototype knee actuator on a test stand (position-controlled drive, kp = 80 Nm/rad)."""
import json, pathlib
import numpy as np
import mj
from gen import train_signal, heldout_signal, write, ENC

EX = pathlib.Path(__file__).parents[1] / "examples"
EX.mkdir(exist_ok=True)
P = dict(armature=0.085, damping=0.12, frictionloss=1.6, kp=80.0, kv=2.4, tau_max=28.0, delay=0.012)
UN = dict(cog_amp=0.6, cog_n=24, stribeck=0.4)
rng = np.random.default_rng(7)
for kind, (t, c) in (("train", train_signal(12)), ("heldout", heldout_signal(8, rng))):
    out = mj.simulate(P, "position", t, c * 0.5, UN)
    q = np.round((out[:, 1] + rng.normal(0, 2e-4, len(t))) / ENC) * ENC
    write(EX / f"knee_{kind}.csv", t, c * 0.5, q)
(EX / "knee.json").write_text(json.dumps(dict(mode="position", kp=P["kp"], joint="knee", truth=P, unmodeled=UN), indent=1) + "\n")
print("examples written")

# Second example: wheel motor driven by torque (current x Kt), no position loop.
PW = dict(armature=0.012, damping=0.04, frictionloss=0.18, kp=0.0, kv=0.0, tau_max=1e6, delay=0.004)
UNW = dict(cog_amp=0.02, cog_n=16, stribeck=0.05)
for kind, (t, c) in (("train", train_signal(12)), ("heldout", heldout_signal(8, rng))):
    out = mj.simulate(PW, "torque", t, c * 0.6, UNW)
    q = np.round((out[:, 1] + rng.normal(0, 2e-4, len(t))) / ENC) * ENC
    write(EX / f"wheel_{kind}.csv", t, c * 0.6, q)
(EX / "wheel.json").write_text(json.dumps(dict(mode="torque", joint="wheel", truth=PW, unmodeled=UNW), indent=1) + "\n")
