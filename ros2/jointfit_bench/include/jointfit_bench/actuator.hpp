#pragma once
#include <algorithm>
#include <cmath>

namespace jointfit_bench
{
// One joint stepped exactly like MuJoCo (integrator="implicitfast", default solref/solimp for frictionloss).
// Mirrors src/model.js; test_core.cpp checks it against trajectories recorded from MuJoCo.
struct Actuator
{
  bool position_mode = true;
  double armature = 0.01, load_inertia = 1e-5, damping = 0.0, frictionloss = 0.0;
  double kp = 0.0, kv = 0.0, tau_max = 1e9;
  double q = 0.0, v = 0.0;

  void step(double cmd, double dt)
  {
    const double M = armature + load_inertia;
    const double R = ((1.0 - 0.9) / 0.9) / M;
    const double bref = 2.0 / (0.95 * 0.02);
    double u = position_mode ? kp * (cmd - q) - kv * v : cmd;
    const bool clamped = std::abs(u) > tau_max;
    if (clamped) {u = std::copysign(tau_max, u);}
    const double fs = u - damping * v;
    double ff = 0.0;
    if (frictionloss > 0.0) {
      ff = std::clamp((-bref * v - fs / M) / (1.0 / M + R), -frictionloss, frictionloss);
    }
    const double D = damping + (position_mode && !clamped ? kv : 0.0);
    v += dt * (fs + ff) / (M + dt * D);
    q += dt * v;
  }
};
}  // namespace jointfit_bench
