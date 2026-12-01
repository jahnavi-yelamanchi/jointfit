# /// script
# requires-python = ">=3.10"
# dependencies = ["mujoco>=3.2", "numpy"]
# ///
"""Load fitted params into MuJoCo and score them on held-out logs. Writes eval/results.json; exits 1 on a failed gate."""
import json, pathlib, sys
import numpy as np
import mujoco
import mj

HERE = pathlib.Path(__file__).parent
OUT = HERE / "out"
GATES = {  # fixed before the first full run
    "armature_med_rel_err": ("<=", 0.10), "damping_total_med_rel_err": ("<=", 0.15),
    "frictionloss_med_rel_err": ("<=", 0.15), "tau_max_med_rel_err": ("<=", 0.10),
    "delay_med_abs_err_ms": ("<=", 1.0), "heldout_fit_over_oracle_med": ("<=", 1.25),
    "heldout_fit_over_nominal_med": ("<=", 0.5), "dr_range_coverage": (">=", 0.8),
    "js_mujoco_rmse_mismatch_max": ("<=", 1e-6),
}


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def main():
    truth = {r["id"]: r for r in json.loads((OUT / "truth.json").read_text())}
    fitted = json.loads((OUT / "fitted.json").read_text())
    rng = np.random.default_rng(1)
    err = {k: [] for k in ("armature", "damping_total", "frictionloss", "tau_max", "delay_ms", "kv")}
    ratio_oracle, ratio_nominal, cover, mismatch, rows = [], [], [], [], []
    for f in fitted:
        tr = truth[f["id"]]
        mode, P = tr["mode"], tr["params"]
        F = {k: v["value"] for k, v in f["params"].items()}
        fp = dict(armature=F["armature"], damping=F["damping"], frictionloss=F["frictionloss"], delay=F["delay"],
                  kp=F.get("kp", 0.0), kv=F.get("kv", 0.0), tau_max=F.get("tauMax", 1e6))
        nominal = {k: (v * float(np.exp(rng.uniform(np.log(0.5), np.log(2)))) if k in ("armature", "damping", "frictionloss", "kv", "tau_max") and mode == "position" or k in ("armature", "damping", "frictionloss") else v) for k, v in P.items()}
        nominal["delay"] = 0.0  # datasheet models rarely include transport delay
        rel = lambda a, b: abs(a - b) / abs(b)
        err["armature"].append(rel(fp["armature"], P["armature"]))
        err["damping_total"].append(rel(fp["damping"] + fp["kv"], P["damping"] + P["kv"]))
        err["frictionloss"].append(rel(fp["frictionloss"], P["frictionloss"]))
        err["delay_ms"].append(abs(fp["delay"] - P["delay"]) * 1e3)
        if mode == "position":
            err["kv"].append(rel(fp["kv"], P["kv"]))
            if tr["saturated"]:
                err["tau_max"].append(rel(fp["tau_max"], P["tau_max"]))
        for k, v in f["params"].items():
            if v["range"]:
                tv = P["tau_max" if k == "tauMax" else k]
                cover.append(v["range"][0] <= tv <= v["range"][1])
        log = np.loadtxt(OUT / f"{f['id']}_heldout.csv", delimiter=",", skiprows=1)
        t, cmd, q = log.T
        r = {name: rmse(mj.predict_segments(p, mode, t, cmd, q), q) for name, p in (("oracle", P), ("fitted", fp), ("nominal", nominal))}
        ratio_oracle.append(r["fitted"] / r["oracle"])
        ratio_nominal.append(r["fitted"] / r["nominal"])
        mismatch.append(abs(r["fitted"] - f["heldoutRmseJs"]))
        rows.append(dict(id=f["id"], mode=mode, **{f"heldout_rmse_{k}": v for k, v in r.items()}, fit_ms=round(f["ms"])))

    med = lambda x: float(np.median(x)) if x else float("nan")
    res = {
        "mujoco": mujoco.__version__, "actuators": len(fitted),
        "position_mode": sum(truth[f["id"]]["mode"] == "position" for f in fitted),
        **{f"{k}_med_rel_err" if k != "delay_ms" else "delay_med_abs_err_ms": med(v) for k, v in err.items()},
        **{f"{k}_p90": float(np.percentile(v, 90)) for k, v in err.items() if v},
        "heldout_fit_over_oracle_med": med(ratio_oracle), "heldout_fit_over_nominal_med": med(ratio_nominal),
        "dr_range_coverage": float(np.mean(cover)), "js_mujoco_rmse_mismatch_max": float(np.max(mismatch)),
        "fit_ms_median": med([r["fit_ms"] for r in rows]), "per_actuator": rows,
    }
    failed = [k for k, (op, g) in GATES.items() if not (res[k] <= g if op == "<=" else res[k] >= g)]
    res["gates"] = {k: f"{op} {g}" for k, (op, g) in GATES.items()}
    res["failed"] = failed
    print(json.dumps({k: v for k, v in res.items() if k != "per_actuator"}, indent=2))
    if len(sys.argv) < 2:
        (HERE / "results.json").write_text(json.dumps(res, indent=1) + "\n")
    for k in failed:
        print(f"GATE FAIL {k}: {res[k]} vs {GATES[k]}", file=sys.stderr)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
