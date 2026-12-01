# jointfit

**Make your MuJoCo joint behave like the real one.** Log a real actuator following a short excitation profile, then drop the CSV into the site. You get the MuJoCo parameters that reproduce it (`armature`, `damping`, `frictionloss`, actuator `kv`, `forcerange` and the command delay), each with an uncertainty and a domain-randomization range. Fitting runs in the browser.

**Try it: https://jahnavi-yelamanchi.github.io/jointfit/**: click **Open** on an example. To try the upload, download a log and its check log, then drop them on the page:
- Knee actuator, position control (kp 80): [knee_train.csv](examples/knee_train.csv), [knee_heldout.csv](examples/knee_heldout.csv)
- Wheel motor, torque control: [wheel_train.csv](examples/wheel_train.csv), [wheel_heldout.csv](examples/wheel_heldout.csv)

![jointfit demo](docs/demo.gif)

## Why

Sim-trained controllers and RL policies break on hardware when the sim joint is off: rotor inertia missing, friction guessed, a 10 ms bus delay unmodeled. The usual fix is editing XML by hand until the plots look close. jointfit makes it a 2-minute measurement:

1. `ros2 launch jointfit_bench bench.launch.py fake:=false joint:=knee` drives the joint through a chirp, saturating steps and a slow triangle. It logs `t,cmd,q` from `/joint_states`, and aborts and holds if the joint leaves a safety window.
2. Drop the CSV (plus a second motion for a held-out check) on the site.
3. Paste the MJCF snippet and feed the randomization ranges to training.

## How it fits

- The simulator in `src/model.js` steps exactly like MuJoCo `implicitfast`, including the soft-constraint `frictionloss` and implicit `damping`/`kv`. It matches MuJoCo trajectories to 1e-11 rad, so the numbers carry over without translation.
- Fitting is output-error Levenberg-Marquardt over log-parameters, with multiple starts over delay, torque limit and damping split.
- It scores 0.5 s predictions restarted from the measured state. Full-length replays drift, because a torque-driven joint is an integrator.
- Uncertainty comes from the Jacobian, inflated by the residual autocorrelation time. Randomization ranges are ±2σ, never tighter than ±10%. If the log can't pin down a parameter, the result says so and suggests what motion to add.
- Position-controlled drives need `kp` from the drive config. Position data alone only shows ratios to `kp`.

## Evals

```bash
npm test        # JS sim vs MuJoCo golden trajectories, exact recovery, CSV parser, MJCF export
npm run eval    # 60 random actuators: MuJoCo -> fit -> back into MuJoCo on held-out motion (needs uv)
npm run bench   # ROS 2 in Docker: colcon build + gtest, excitation node -> fake joint -> CSV -> fit
```

The eval "hardware" is MuJoCo plus effects jointfit's model doesn't have: cogging, Stribeck friction, a 14-bit encoder and sensor noise. Fitted params are written back into real MuJoCo and scored on a held-out motion. Gates were fixed before the first full run; `eval/results.json` has per-actuator numbers.

| Metric (60 actuators, 40 position / 20 torque) | Gate | Result |
|---|---|---|
| armature, median rel. error | ≤ 10% | 0.9% |
| total damping (`damping`+`kv`) | ≤ 15% | 0.4% |
| frictionloss | ≤ 15% | 3.5% |
| torque limit (when the log saturates) | ≤ 10% | 5.2% |
| command delay, median abs. error | ≤ 1 ms | 0.26 ms |
| held-out error vs true params | ≤ 1.25× | 1.00× |
| held-out error vs hand-tuned guess (±2× params, no delay) | ≤ 0.5× | 0.11× |
| true value inside randomization range | ≥ 80% | 90% |
| browser numbers vs MuJoCo replay | ≤ 1e-6 rad | 6e-16 |
| ROS 2 end-to-end (`ros2/check.js`) | ≤ 10–15% | ≤ 3% all params |

Known limit: the joint `damping` and the drive's `kv` can only be told apart when the drive saturates. Their sum is always solid (`kv` alone has a p90 error of 83%), and the site warns when the log can't separate them.

## Layout

```
index.html, style.css, src/app.js, src/worker.js   site (no build, no deps)
src/model.js      MuJoCo-equivalent joint + actuator step
src/fit.js        LM fit, uncertainty, held-out replay
src/export.js     MJCF snippet + randomization ranges
eval/             MuJoCo ground truth (gen.py), batch fit, MuJoCo validation, golden trajectories
ros2/             jointfit_bench: excitation_node, fake_joint_node (C++), launch, gtest, Dockerfile
```
