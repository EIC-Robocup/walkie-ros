#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

#include "cubemars_hardware/position_estimator.hpp"

namespace cubemars_hardware
{
namespace
{

TEST(PositionUnwrapperTest, UnwrapsNominal3200DegPeriodMultiTurn)
{
  PositionUnwrapper u;
  // Simulate 75 full output revolutions (~270,000 counts = 27,000 deg) wrapping at +/-32000
  const double total_counts = 270000.0;
  const double step_counts = 50.0;
  double true_counts = 0.0;

  u.update(0);
  while (true_counts < total_counts) {
    true_counts += step_counts;
    double wrapped = std::fmod(true_counts + 32000.0, 64000.0);
    if (wrapped < 0.0) {
      wrapped += 64000.0;
    }
    wrapped -= 32000.0;
    u.update(static_cast<std::int16_t>(std::llround(wrapped)));
  }

  EXPECT_NEAR(u.counts, total_counts, 1.0);
}

TEST(PositionUnwrapperTest, UnwrapsInt16PeriodReverse)
{
  PositionUnwrapper u;
  u.update(-32700);
  // Step -100 counts -> wraps from -32768 to +32736 (period 65536)
  EXPECT_DOUBLE_EQ(u.update(32736), -32800.0);
  // Step back +100 counts
  EXPECT_DOUBLE_EQ(u.update(-32700), -32700.0);
}

TEST(PositionEstimatorTest, HybridStaysUnsaturatedWhenFirmwareWraps)
{
  PositionEstimatorConfig cfg;
  cfg.mode = PositionFeedbackMode::kHybrid;
  PositionEstimator est(cfg);
  est.reset(0.0, true);

  const double dt = 0.02;        // 50 Hz
  const double omega = 18.8;     // ~3 cm/s on Walkie lift
  double true_rad = 0.0;

  // Run 420 rad (~66.8 revs, full lift stroke) with +/-32000 wrapping firmware
  const int steps = static_cast<int>(420.0 / (omega * dt));
  for (int k = 0; k < steps; ++k) {
    true_rad += omega * dt;
    const double true_counts = true_rad / kCountsToRad;
    double wrapped = std::fmod(true_counts + 32000.0, 64000.0);
    if (wrapped < 0.0) {
      wrapped += 64000.0;
    }
    wrapped -= 32000.0;
    est.update(static_cast<std::int16_t>(std::llround(wrapped)), omega, dt);
  }

  EXPECT_FALSE(est.is_saturated());
  EXPECT_NEAR(est.angle_rad(), true_rad, 0.05);
}

TEST(PositionEstimatorTest, HybridIntegratesVelocityWhenClampedAndReanchorsOnReturn)
{
  PositionEstimatorConfig cfg;
  cfg.mode = PositionFeedbackMode::kHybrid;
  cfg.saturation_threshold = 31900;
  PositionEstimator est(cfg);
  est.reset(0.0, true);

  const double dt = 0.02;        // 50 Hz
  const double omega = 18.8;     // rad/s (~3 cm/s on AK45-10 lift)
  double true_rad = 0.0;

  auto clamped_raw = [](double rad) -> std::int16_t {
      const double counts = std::clamp(rad / kCountsToRad, -32000.0, 32000.0);
      return static_cast<std::int16_t>(std::llround(counts));
    };

  // Drive down from 0 rad to ~416 rad (top 0.7435 m -> bottom 0.08 m)
  const int down_steps = static_cast<int>(416.0 / (omega * dt));
  for (int k = 0; k < down_steps; ++k) {
    true_rad += omega * dt;
    est.update(clamped_raw(true_rad), omega, dt);
  }

  EXPECT_TRUE(est.is_saturated());
  EXPECT_NEAR(est.angle_rad(), true_rad, 0.5);

  // Inject slight velocity noise on the way back up so integration accumulates small drift,
  // then verify re-anchoring eliminates it once back inside the unsaturated zone.
  const double noisy_omega = -omega * 0.98;
  while (true_rad > 20.0) {
    true_rad -= omega * dt;
    est.update(clamped_raw(true_rad), noisy_omega, dt);
  }

  EXPECT_FALSE(est.is_saturated());
  EXPECT_NEAR(est.angle_rad(), true_rad, 0.01);
}

TEST(PositionEstimatorTest, VelocityIntegrateMode)
{
  PositionEstimatorConfig cfg;
  cfg.mode = PositionFeedbackMode::kVelocityIntegrate;
  PositionEstimator est(cfg);
  est.reset(0.0, true);

  // Constant 10 rad/s for 2.0 s -> 20 rad regardless of pinned pos_raw
  for (int k = 0; k < 100; ++k) {
    est.update(32000, 10.0, 0.02);
  }
  EXPECT_NEAR(est.angle_rad(), 20.0, 0.15);
}

TEST(PositionEstimatorTest, ParseModeStrings)
{
  PositionFeedbackMode mode;
  EXPECT_TRUE(parse_position_feedback_mode("unwrap", mode));
  EXPECT_EQ(mode, PositionFeedbackMode::kUnwrap);
  EXPECT_TRUE(parse_position_feedback_mode("velocity_integrate", mode));
  EXPECT_EQ(mode, PositionFeedbackMode::kVelocityIntegrate);
  EXPECT_TRUE(parse_position_feedback_mode("hybrid", mode));
  EXPECT_EQ(mode, PositionFeedbackMode::kHybrid);
  EXPECT_FALSE(parse_position_feedback_mode("invalid", mode));
}

}  // namespace
}  // namespace cubemars_hardware
