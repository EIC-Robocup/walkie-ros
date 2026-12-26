#include <gtest/gtest.h>

#include <vector>

#include "walkie_freedrive/freedrive_core.hpp"

using walkie_freedrive::Command;
using walkie_freedrive::FreedriveCore;
using walkie_freedrive::Params;
using walkie_freedrive::Phase;

namespace
{
const std::vector<double> kKp{400, 167, 167, 120, 47, 47, 47};
const std::vector<double> kKd{2.75, 2.5, 2.0, 2.0, 2.0, 2.0, 2.0};

FreedriveCore make(std::vector<double> q)
{
  FreedriveCore c;
  c.configure({1, 2, 3, 4, 5, 6, 7}, kKp, kKd, std::vector<double>(7, -3.0),
    std::vector<double>(7, 3.0));
  c.start(q.data());
  return c;
}

void run(FreedriveCore & c, double secs, const std::vector<double> & q,
  const std::vector<double> & dq, Command & out)
{
  for (int i = 0; i < static_cast<int>(secs * 50); ++i) {
    c.update(0.02, q.data(), dq.data(), out);
  }
}
}  // namespace

TEST(FreedriveCore, StartsInPositionWithConfigGains)
{
  std::vector<double> q(7, 0.3), dq(7, 0.0);
  auto c = make(q);
  Command out;
  c.update(0.02, q.data(), dq.data(), out);
  EXPECT_EQ(c.phase(), Phase::kPosition);
  for (int i = 0; i < 7; ++i) {
    EXPECT_DOUBLE_EQ(out.kp[i], kKp[i]);
    EXPECT_DOUBLE_EQ(out.kd[i], kKd[i]);
    EXPECT_DOUBLE_EQ(out.q[i], 0.3);
    EXPECT_DOUBLE_EQ(out.tau[i], 0.0);
  }
}

TEST(FreedriveCore, RampsInThenLatchesHoldAndRampsOutWhereTheArmIs)
{
  std::vector<double> q(7, 0.3), dq(7, 0.0);
  auto c = make(q);
  Command out;
  c.set_enabled(true);
  c.update(0.02, q.data(), dq.data(), out);
  EXPECT_EQ(c.phase(), Phase::kRampIn);
  EXPECT_DOUBLE_EQ(out.q[1], 0.3);  // anchored where it was
  run(c, 0.6, q, dq, out);
  EXPECT_DOUBLE_EQ(c.blend(), 1.0);
  run(c, 0.5, q, dq, out);           // idle > hold_t_idle
  EXPECT_EQ(c.phase(), Phase::kHold);
  run(c, 0.5, q, dq, out);
  EXPECT_NEAR(out.kp[0], 0.1 * 400, 1e-9);
  EXPECT_NEAR(out.kd[0], 0.8, 1e-9);

  // pushed: moves 0.2 rad -> release
  std::vector<double> q2 = q;
  q2[1] = 0.5;
  std::vector<double> dq2(7, 0.0);
  dq2[1] = 0.5;
  run(c, 0.1, q2, dq2, out);
  EXPECT_EQ(c.phase(), Phase::kFree);
  EXPECT_GT(out.tau[1], 0.0);        // friction compensation along the motion

  // off: holds the pose at the moment of the request, ramps the gains back
  c.set_enabled(false);
  run(c, 0.1, q2, std::vector<double>(7, 0.0), out);
  EXPECT_EQ(c.phase(), Phase::kRampOut);
  run(c, 0.6, q2, std::vector<double>(7, 0.0), out);
  EXPECT_EQ(c.phase(), Phase::kPosition);
  EXPECT_DOUBLE_EQ(out.q[1], 0.5);
  EXPECT_DOUBLE_EQ(out.kp[1], 167);
  EXPECT_DOUBLE_EQ(out.tau[1], 0.0);
}

TEST(FreedriveCore, WallPushesAwayFromLimit)
{
  std::vector<double> q(7, 0.0), dq(7, 0.0);
  q[3] = 2.95;  // upper limit 3.0, wall from 2.9
  auto c = make(q);
  c.params().hold_enabled = false;
  Command out;
  c.set_enabled(true);
  run(c, 1.0, q, dq, out);
  EXPECT_LT(out.tau[3], 0.0);
  EXPECT_DOUBLE_EQ(out.tau[0], 0.0);
}

TEST(FreedriveCore, SkippedJointUsesItsOwnNumber)
{
  FreedriveCore c;  // joint 2 fixed: joints 1,3..7
  c.configure({1, 3, 4, 5, 6, 7}, {400, 167, 120, 47, 47, 47}, {2.75, 2, 2, 2, 2, 2},
    std::vector<double>(6, -3.0), std::vector<double>(6, 3.0));
  std::vector<double> q(6, 0.1), dq(6, 0.0);
  c.start(q.data());
  c.params().hold_enabled = false;
  Command out;
  c.set_enabled(true);
  run(c, 1.0, q, dq, out);
  EXPECT_NEAR(out.kd[1], 0.5, 1e-12);   // joint 3's kd_free, not joint 2's
}

TEST(FreedriveParams, SetByName)
{
  Params p;
  EXPECT_TRUE(p.set("friction_alpha", 0.5));
  EXPECT_DOUBLE_EQ(p.friction_alpha, 0.5);
  EXPECT_FALSE(p.set("friction_alpha", -1.0));
  EXPECT_FALSE(p.set("nope", 1.0));
  const double kd[7] = {1, 1, 1, 1, 1, 1, 1};
  EXPECT_TRUE(p.set_array("kd_free", kd, 7));
  EXPECT_FALSE(p.set_array("kd_free", kd, 6));
  EXPECT_TRUE(p.set("hold_enabled", 0.0));
  EXPECT_FALSE(p.hold_enabled);
}
