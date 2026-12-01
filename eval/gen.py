# /// script
# requires-python = ">=3.10"
# dependencies = ["mujoco>=3.2", "numpy"]
# ///
"""Random actuators simulated in MuJoCo plus unmodeled effects and sensor noise: the 'hardware' for the eval.
Writes eval/out/<id>_{train,heldout}.csv and eval/out/truth.json."""
import json, pathlib, sys
import numpy as np
import mj

OUT = pathlib.Path(__file__).with_name("out")
N_POS, N_TQ = (int(x) for x in (sys.argv[1:3] if len(sys.argv) > 2 else (40, 20)))
ENC = 2 * np.pi / 2**14  # 14-bit encoder


def train_signal(T):
    """Chirp 0.2->6 Hz, then +-1 / +-0.4 steps, then a slow triangle (friction)."""
    t = np.arange(0, T, mj.DT)
    a, b = 0.5 * T, 0.75 * T
    f = 0.2 + 5.8 * np.minimum(t, a) / a
    c = np.sin(2 * np.pi * np.cumsum(f) * mj.DT)
    s = (t >= a) & (t < b)
    k = ((t[s] - a) // 0.5).astype(int)
    c[s] = np.where(k % 2 == 0, 1, -1) * np.where((k // 2) % 2 == 0, 1.0, 0.4)
    s = t >= b
    c[s] = 4 * np.abs(((t[s] - b) * 0.25) % 1 - 0.5) - 1
    return t, c


def heldout_signal(T, rng):
    """Different shape from training: multisine plus random steps."""
    t = np.arange(0, T, mj.DT)
    c = sum(rng.uniform(0.15, 0.35) * np.sin(2 * np.pi * rng.uniform(0.3, 3) * t + rng.uniform(0, 6)) for _ in range(3))
    edges = np.cumsum(rng.uniform(0.3, 1.0, 40))
    c += 0.5 * rng.uniform(-1, 1, 41)[np.searchsorted(edges, t)]
    return t, c


def write(path, t, cmd, q):
    np.savetxt(path, np.c_[t, cmd, q], delimiter=",", header="t,cmd,q", comments="", fmt=["%.4f", "%.6g", "%.7g"])


def main():
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    lu = lambda lo, hi: float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    truth = []
    for i in range(N_POS + N_TQ):
        mode = "position" if i < N_POS else "torque"
        p = dict(armature=lu(0.003, 0.3), damping=lu(0.005, 1.0), delay=float(rng.uniform(0, 0.025)))
        if mode == "position":
            amp = 0.5
            p["kp"] = lu(10, 300)
            p["kv"] = max(0.01, 2 * rng.uniform(0.2, 1.2) * np.sqrt(p["kp"] * p["armature"]) - p["damping"])
            scale = p["kp"] * amp
            p["frictionloss"] = scale * lu(0.01, 0.15)
            p["tau_max"] = scale * rng.uniform(0.4, 2.0)
        else:
            p.update(kp=0.0, kv=0.0, frictionloss=lu(0.02, 1.0), tau_max=1e6)
            scale = amp = p["frictionloss"] * rng.uniform(2, 5)
        un = dict(cog_amp=scale * rng.uniform(0, 0.03), cog_n=int(rng.integers(8, 40)),
                  stribeck=p["frictionloss"] * rng.uniform(0, 0.4))
        rec = dict(id=f"{i:03d}", mode=mode, params=p, unmodeled=un)
        for kind, (t, c) in (("train", train_signal(12)), ("heldout", heldout_signal(8, rng))):
            out = mj.simulate(p, mode, t, c * amp, un)
            q = np.round((out[:, 1] + rng.normal(0, 2e-4, len(t))) / ENC) * ENC
            write(OUT / f"{rec['id']}_{kind}.csv", t, c * amp, q)
            if kind == "train":
                rec["saturated"] = bool(np.max(np.abs(out[:, 3])) > 0.999 * p["tau_max"])
        truth.append(rec)
    (OUT / "truth.json").write_text(json.dumps(truth, indent=1))
    print(f"{len(truth)} actuators -> {OUT}")


if __name__ == "__main__":
    main()
