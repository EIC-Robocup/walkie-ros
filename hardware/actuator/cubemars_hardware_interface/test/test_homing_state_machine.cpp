#include <gtest/gtest.h>

#include <cmath>
#include <limits>

#include "cubemars_hardware/homing_state_machine.hpp"

namespace cubemars_hardware
{
namespace
{

TEST(HomingStateMachineTest, NominalSequenceSucceedsAndUsesTemporaryOrigin)
{
  HomingConfig cfg;
  cfg.enabled = true;
  cfg.homing_erpm = -8500.0;
  cfg.current_diff_limit_a = 0.85;
  cfg.abs_current_cap_a = 4.0;
  cfg.idle_sample_s = 0.5;
  cfg.backoff_time_s = 1.0;
  cfg.backoff_settle_s = 0.2;
  cfg.search_settle_s = 0.2;
  cfg.baseline_window_s = 0.3;
  cfg.brake_time_s = 0.1;
  cfg.settle_time_s = 0.2;
  cfg.origin_settle_s = 0.1;
  cfg.set_origin_mode = kSetOriginTemporary;

  HomingStateMachine sm(cfg);
  double t = 10.0;
  const double dt = 0.02;
  sm.start(t);

  bool saw_backoff = false;
  bool saw_search = false;
  bool saw_brake = false;
  bool saw_set_origin = false;
  bool saw_just_homed = false;
  std::uint8_t origin_payload = 0xFF;

  for (int tick = 0; tick < 500 && !sm.is_homed(); ++tick) {
    t += dt;
    double current_a = 0.2;
    double vel_erpm = 0.0;

    if (sm.phase() == HomingPhase::kBackoff) {
      saw_backoff = true;
      vel_erpm = 8500.0;
      current_a = 0.6;
    } else if (sm.phase() == HomingPhase::kSearchStop) {
      saw_search = true;
      vel_erpm = -8500.0;
      // Trigger hard-stop current rise after baseline completes (t > 10 + 0.5 + 1.0 + 0.2 + 0.6)
      current_a = (t > 12.6) ? 1.8 : 0.7;
    } else if (sm.phase() == HomingPhase::kBrake) {
      saw_brake = true;
      vel_erpm = 2000.0;
      current_a = 0.5;
    }

    const HomingStepOutput out = sm.step(t, current_a, vel_erpm, true);
    if (out.action == HomingActionType::kSendSetOrigin) {
      saw_set_origin = true;
      origin_payload = out.set_origin_mode;
    }
    if (out.just_homed) {
      saw_just_homed = true;
    }
  }

  EXPECT_TRUE(saw_backoff);
  EXPECT_TRUE(saw_search);
  EXPECT_TRUE(saw_brake);
  EXPECT_TRUE(saw_set_origin);
  EXPECT_EQ(origin_payload, kSetOriginTemporary);
  EXPECT_TRUE(saw_just_homed);
  EXPECT_TRUE(sm.is_homed());
  EXPECT_FALSE(sm.is_failed());
}

TEST(HomingStateMachineTest, AbortsOnBackoffCurrentCap)
{
  HomingConfig cfg;
  cfg.enabled = true;
  cfg.idle_sample_s = 0.1;
  cfg.backoff_time_s = 1.0;
  cfg.abs_current_cap_a = 4.0;

  HomingStateMachine sm(cfg);
  double t = 0.0;
  sm.start(t);

  // Finish idle sample
  sm.step(0.15, 0.2, 0.0, true);
  EXPECT_EQ(sm.phase(), HomingPhase::kBackoff);

  // Exceed abs current cap during backoff
  const HomingStepOutput out = sm.step(0.20, 4.5, 1000.0, true);
  EXPECT_TRUE(out.just_failed);
  EXPECT_EQ(out.action, HomingActionType::kSendZeroCurrent);
  EXPECT_TRUE(sm.is_failed());
}

TEST(HomingStateMachineTest, AbortsOnSearchStall)
{
  HomingConfig cfg;
  cfg.enabled = true;
  cfg.idle_sample_s = 0.05;
  cfg.backoff_time_s = 0.05;
  cfg.backoff_settle_s = 0.05;
  cfg.stall_vel_erpm = 500.0;
  cfg.stall_timeout_s = 1.5;

  HomingStateMachine sm(cfg);
  sm.start(0.0);
  sm.step(0.1, 0.1, 0.0, true);   // -> kBackoff
  sm.step(0.2, 0.1, 0.0, true);   // -> kBackoffSettle
  sm.step(0.3, 0.1, 0.0, true);   // -> kSearchStop
  EXPECT_EQ(sm.phase(), HomingPhase::kSearchStop);

  // Motor stays at 0 ERPM for > 1.5 s
  HomingStepOutput out;
  for (double t = 0.35; t <= 2.0 && !sm.is_failed(); t += 0.05) {
    out = sm.step(t, 0.3, 0.0, true);
  }
  EXPECT_TRUE(sm.is_failed());
  EXPECT_TRUE(out.just_failed);
  EXPECT_EQ(out.action, HomingActionType::kSendZeroCurrent);
}

TEST(HomingStateMachineTest, AbortsOnSearchMaxDuration)
{
  HomingConfig cfg;
  cfg.enabled = true;
  cfg.idle_sample_s = 0.05;
  cfg.backoff_time_s = 0.05;
  cfg.backoff_settle_s = 0.05;
  cfg.search_settle_s = 0.1;
  cfg.baseline_window_s = 0.1;
  cfg.max_search_duration_s = 2.0;

  HomingStateMachine sm(cfg);
  sm.start(0.0);
  sm.step(0.1, 0.1, 0.0, true);   // -> kBackoff
  sm.step(0.2, 0.1, 0.0, true);   // -> kBackoffSettle
  sm.step(0.3, 0.1, 0.0, true);   // -> kSearchStop

  for (double t = 0.35; t <= 2.5 && !sm.is_failed(); t += 0.05) {
    sm.step(t, 0.5, -8500.0, true);
  }
  EXPECT_TRUE(sm.is_failed());
}

TEST(CommandHoldActionTest, HoldsUntilGenuineNewCommand)
{
  const double hold_target = 0.7435;
  double held_cmd = 0.50;
  const double tol = 0.005;

  EXPECT_EQ(command_hold_action(std::numeric_limits<double>::quiet_NaN(), held_cmd, hold_target, tol),
    HoldAction::kKeep);
  EXPECT_EQ(command_hold_action(0.50, held_cmd, hold_target, tol), HoldAction::kKeep);
  EXPECT_EQ(command_hold_action(0.7435, held_cmd, hold_target, tol), HoldAction::kSnap);
  EXPECT_TRUE(std::isnan(held_cmd));
  // After snap cleared held_cmd, returning to 0.50 is a real command and releases hold.
  EXPECT_EQ(command_hold_action(0.50, held_cmd, hold_target, tol), HoldAction::kRelease);
}

}  // namespace
}  // namespace cubemars_hardware
