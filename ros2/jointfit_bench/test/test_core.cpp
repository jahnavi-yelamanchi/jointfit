#include <gtest/gtest.h>
#include <cmath>
#include "jointfit_bench/actuator.hpp"
#include "jointfit_bench/excitation.hpp"

using jointfit_bench::Actuator;

// Same command and reference values as test/golden.json (recorded from MuJoCo 4.0.1).
static double golden_cmd(double t, double a)
{
  if (t < 0) {t = 0;}
  return t < 1.2 ? a * std::sin(2 * M_PI * (0.5 * t + 1.5 * t * t)) : (static_cast<int>(t / 0.3) % 2 == 0 ? a : -a);
}

static double run(Actuator act, double delay, double amp, int steps)
{
  for (int k = 0; k < steps; ++k) {act.step(golden_cmd(k * 0.001 - delay, amp), 0.001);}
  return act.q;
}

TEST(Actuator, MatchesMujocoPositionMode)
{
  Actuator a;
  a.armature = 0.02; a.damping = 0.3; a.frictionloss = 0.4; a.kp = 40; a.kv = 0.8; a.tau_max = 6;
  EXPECT_NEAR(run(a, 0.008, 0.6, 500), -0.19186335966600307, 1e-9);
  EXPECT_NEAR(run(a, 0.008, 0.6, 1000), -0.4725323310379145, 1e-9);
  EXPECT_NEAR(run(a, 0.008, 0.6, 1990), 0.6382958075111175, 1e-9);
}

TEST(Actuator, MatchesMujocoTorqueMode)
{
  Actuator a;
  a.position_mode = false; a.armature = 0.05; a.damping = 0.2; a.frictionloss = 0.3; a.tau_max = 5;
  EXPECT_NEAR(run(a, 0.005, 2.5, 500), 1.5379210166593567, 1e-9);
  EXPECT_NEAR(run(a, 0.005, 2.5, 1990), 2.544820261326793, 1e-9);
}

TEST(Excitation, BoundedAndPhased)
{
  const double T = 12.0;
  for (double t = 0; t <= T; t += 0.001) {ASSERT_LE(std::abs(jointfit_bench::excitation(t, T)), 1.0 + 1e-12);}
  EXPECT_DOUBLE_EQ(jointfit_bench::excitation(6.1, T), 1.0);    // first step
  EXPECT_DOUBLE_EQ(jointfit_bench::excitation(7.1, T), 0.4);    // small step
  EXPECT_DOUBLE_EQ(jointfit_bench::excitation(9.0, T), 1.0);    // triangle peak
  EXPECT_DOUBLE_EQ(jointfit_bench::excitation(T + 1, T), 0.0);  // hold after
}
