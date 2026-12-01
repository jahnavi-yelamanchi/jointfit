#pragma once
#include <cmath>

namespace jointfit_bench
{
// Unit-amplitude identification profile over [0, T] (same as eval/gen.py train_signal):
//   [0, T/2)     chirp 0.2 -> 6 Hz: inertia, damping, delay
//   [T/2, 3T/4)  +-1 / +-0.4 steps every 0.5 s: torque limit, b vs kv
//   [3T/4, T]    0.25 Hz triangle: slow motion and reversals for friction
inline double excitation(double t, double T)
{
  const double a = 0.5 * T, b = 0.75 * T;
  if (t < 0.0 || t > T) {return 0.0;}
  if (t < a) {return std::sin(2.0 * M_PI * (0.2 * t + 2.9 * t * t / a));}
  if (t < b) {
    const int k = static_cast<int>((t - a) / 0.5);
    return (k % 2 == 0 ? 1.0 : -1.0) * ((k / 2) % 2 == 0 ? 1.0 : 0.4);
  }
  return 4.0 * std::abs(std::fmod((t - b) * 0.25, 1.0) - 0.5) - 1.0;
}
}  // namespace jointfit_bench
