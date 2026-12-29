// GripperCore against a small plant: motor at 1 kHz, controller at 50 Hz, friction, an elastic object.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <functional>

#include "walkie_freedrive/gripper_core.hpp"

using walkie_freedrive::GripperCommand;
using walkie_freedrive::GripperCore;
using walkie_freedrive::GripperPhase;

namespace
{
struct Sim
{
  GripperCore core;
  GripperCommand cmd;
  double phi, w = 0.0, object = -1.0, k = 20.0, friction = 0.1;  // object: phi where it is touched
  double tau = 0.0;   // motor torque, + closes
  double t = 0.0;
  explicit Sim(double phi0) : phi(phi0) {}
  void run(double secs, const std::function<double(Sim &)> & hand = [](Sim &) {return 0.0;})
  {
    for (int i = 0; i < static_cast<int>(secs * 1000); ++i, t += 0.001) {
      if (i % 20 == 0) {core.update(0.02, phi, w, cmd);}
      tau = std::clamp(cmd.kp * (phi - cmd.phi_des) + cmd.kd * w + cmd.tau_ff, -10.0, 10.0);
      double f = hand(*this) - tau;                       // + opens
      if (phi < object) {f += k * (object - phi) - 0.05 * w;}
      const double J = 0.005;
      const double w1 = w + f / J * 0.001;
      const double df = friction / J * 0.001;
      w = std::fabs(w1) <= df ? 0.0 : w1 - std::copysign(df, w1);
      phi += w * 0.001;
      if (phi < 0.0) {phi = 0.0; w = std::max(w, 0.0);}
      if (phi > 1.0472) {phi = 1.0472; w = std::min(w, 0.0);}
    }
  }
};

Sim holding(double tau0, double k = 20.0)
{
  Sim s(0.5);
  s.k = k;
  s.object = 0.5 + tau0 / k;      // pressed until it pushes back with tau0
  s.core.start(s.phi, 0.0, tau0, 1.0472);
  return s;
}
double mm(double rad) {return rad / 23.8 * 1000.0;}
}  // namespace

TEST(GripperCore, KeepsTheTorqueItStartedWith)
{
  for (double tau0 : {0.5, 1.0, 2.4}) {
    auto s = holding(tau0);
    EXPECT_EQ(s.core.phase(), GripperPhase::kGrip);
    s.run(5.0);
    EXPECT_EQ(s.core.phase(), GripperPhase::kGrip);
    EXPECT_NEAR(s.tau, tau0, 0.02);
    EXPECT_LT(mm(std::fabs(s.phi - 0.5)), 0.5) << tau0;
  }
}

TEST(GripperCore, GainsGrowWithTheTorque)
{
  auto a = holding(0.8), b = holding(2.4);
  EXPECT_GT(b.core.grip_kp(), 2.0 * a.core.grip_kp());
  EXPECT_GT(b.core.grip_kd(), a.core.grip_kd());
}

TEST(GripperCore, TorqueIsLimited)
{
  auto s = holding(5.0);
  EXPECT_DOUBLE_EQ(s.core.grip_torque(), 3.0);
}

TEST(GripperCore, HoldsBelowTheBreakForceAndOpensAboveIt)
{
  auto s = holding(1.0);
  s.run(1.0);
  s.run(5.0, [](Sim &) {return 0.7;});          // break = 1.8
  EXPECT_EQ(s.core.phase(), GripperPhase::kGrip);
  s.run(1.0);
  EXPECT_EQ(s.core.phase(), GripperPhase::kGrip);
  s.run(0.5, [](Sim &) {return 2.6;});
  EXPECT_EQ(s.core.phase(), GripperPhase::kMove);
  s.object = -1.0;
  const double phi = s.phi;
  s.run(3.0);                                   // stays open, does not grab again
  EXPECT_EQ(s.core.phase(), GripperPhase::kMove);
  EXPECT_LT(mm(std::fabs(s.phi - phi)), 3.0);
}

TEST(GripperCore, SoftObjectSurvivesASqueezeByHand)
{
  auto s = holding(0.8, 3.0);                   // very soft
  s.run(2.0);
  s.run(3.0, [](Sim &) {return -0.8;});
  s.run(3.0);
  EXPECT_EQ(s.core.phase(), GripperPhase::kGrip);
  EXPECT_GT(s.tau, 0.6);
}

TEST(GripperCore, FollowsAnObjectThatShrinks)
{
  auto s = holding(1.0);
  s.run(1.0);
  for (int i = 0; i < 100; ++i) {s.object -= 0.001; s.run(0.05);}
  EXPECT_EQ(s.core.phase(), GripperPhase::kGrip);
  EXPECT_NEAR(s.tau, 1.0, 0.1);
}

TEST(GripperCore, StopsWhenTheObjectIsGone)
{
  auto s = holding(1.0);
  s.run(1.0);
  s.object = -1.0;
  s.run(2.0);
  EXPECT_EQ(s.core.phase(), GripperPhase::kMove);
  EXPECT_LT(std::fabs(s.tau), 0.6);
}

TEST(GripperCore, StaysWhereItIsPutAndResistsASmallPush)
{
  Sim s(0.5);
  s.core.start(0.5, 0.0, 0.0, 1.0472);
  s.run(2.0, [](Sim &) {return 0.4;});
  EXPECT_LT(mm(std::fabs(s.phi - 0.5)), 2.5);
  s.run(1.0);
  EXPECT_EQ(s.core.phase(), GripperPhase::kMove);
  s.run(0.5, [](Sim &) {return 0.9;});
  EXPECT_GT(mm(s.phi - 0.5), 4.0);
  const double phi = s.phi;
  s.run(2.0);
  EXPECT_LT(mm(std::fabs(s.phi - phi)), 3.0);
}

TEST(GripperCore, ClosingOntoAnObjectGrips)
{
  Sim s(0.8);
  s.object = 0.5;
  s.core.start(0.8, 0.0, 0.0, 1.0472);
  s.run(1.5, [](Sim &) {return -0.9;});
  s.run(1.5);
  EXPECT_EQ(s.core.phase(), GripperPhase::kGrip);
  EXPECT_GT(s.tau, 0.75);         // the squeeze, plus some spring if you pressed harder than it
  EXPECT_LT(s.tau, 1.45);
}

TEST(GripperCore, PressingHardOntoASoftObjectStillGrips)
{
  for (double k : {3.0, 8.0}) {
    for (double press : {0.9, 1.5}) {
      Sim s(0.9);
      s.object = 0.8;
      s.k = k;
      s.core.start(0.9, 0.0, 0.0, 1.0472);
      s.run(1.5, [press](Sim &) {return -press;});
      s.run(4.0);
      EXPECT_EQ(s.core.phase(), GripperPhase::kGrip) << k << " " << press;
      EXPECT_GT(s.tau, 0.65) << k << " " << press;
    }
  }
}

TEST(GripperCore, ClosingInTheAirDoesNotSnapShut)
{
  Sim s(0.9);
  s.core.start(0.9, 0.0, 0.0, 1.0472);
  s.run(0.3, [](Sim &) {return -0.9;});
  const double phi = s.phi;
  ASSERT_GT(phi, 0.2);
  s.run(3.0);
  EXPECT_EQ(s.core.phase(), GripperPhase::kMove);
  EXPECT_LT(mm(phi - s.phi), 6.0);
}

TEST(GripperCore, EmptyOrOpeningGripperStartsInMove)
{
  GripperCore c;
  c.start(0.01, 0.0, 1.0, 1.0472);
  EXPECT_EQ(c.phase(), GripperPhase::kMove);
  c.start(1.0, 0.0, -1.0, 1.0472);
  EXPECT_EQ(c.phase(), GripperPhase::kMove);
  c.start(0.5, -1.0, 1.0, 1.0472);
  EXPECT_EQ(c.phase(), GripperPhase::kMove);
}
