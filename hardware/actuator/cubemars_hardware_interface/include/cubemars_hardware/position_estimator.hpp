#ifndef CUBEMARS_HARDWARE__POSITION_ESTIMATOR_HPP_
#define CUBEMARS_HARDWARE__POSITION_ESTIMATOR_HPP_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <string>

namespace cubemars_hardware
{

// CubeMars servo status frames report position as a signed 16-bit integer in 0.1 deg units.
// Depending on firmware revision, leaving the +/-3200 deg range either:
//   (a) wraps at nominal +/-3200.0 deg (+32000 -> -32000, period 64000 counts),
//   (b) wraps as plain int16 (+32767 -> -32768, period 65536 counts), or
//   (c) saturates/clamps at +/-32000 (+/-3200.0 deg).
constexpr std::int32_t kPositionWrapPeriodNominal = 64000;
constexpr std::int32_t kPositionWrapPeriodInt16 = 65536;
constexpr double kCountsToRad = 0.1 * M_PI / 180.0;

// Returns the wrap-corrected signed step from prev_raw to raw (in 0.1 deg counts).
// Ported from OpenFieldAutomation-OFA/cubemars_hardware PR #2 ("Fix odom").
inline std::int32_t unwrap_position_delta(std::int16_t prev_raw, std::int16_t raw)
{
  const std::int32_t delta = static_cast<std::int32_t>(raw) - static_cast<std::int32_t>(prev_raw);
  std::int32_t best = delta;
  for (const std::int32_t period : {kPositionWrapPeriodNominal, kPositionWrapPeriodInt16}) {
    for (const std::int32_t candidate : {delta - period, delta + period}) {
      if (std::abs(candidate) < std::abs(best)) {
        best = candidate;
      }
    }
  }
  return best;
}

// Accumulates raw int16 frames into a continuous multi-turn position (in 0.1 deg counts).
struct PositionUnwrapper
{
  bool initialized{false};
  std::int16_t prev_raw{0};
  double counts{0.0};

  void reset()
  {
    initialized = false;
    prev_raw = 0;
    counts = 0.0;
  }

  // Feed one frame in order. The first frame after reset() anchors the position.
  double update(std::int16_t raw)
  {
    if (!initialized) {
      initialized = true;
      counts = static_cast<double>(raw);
    } else {
      counts += static_cast<double>(unwrap_position_delta(prev_raw, raw));
    }
    prev_raw = raw;
    return counts;
  }
};

enum class PositionFeedbackMode : std::uint8_t
{
  // Multi-turn unwrapping of raw int16 position (default; ideal when firmware wraps).
  kUnwrap = 0,
  // Pure trapezoidal integration of measured output velocity (rad/s) from reset origin.
  kVelocityIntegrate = 1,
  // Uses PositionUnwrapper while unsaturated; if firmware clamps/saturates near +/-32000
  // while the motor is still moving, switches seamlessly to integrating measured velocity
  // and re-anchors to the exact encoder angle once the motor returns inside the rail.
  kHybrid = 2,
};

inline bool parse_position_feedback_mode(const std::string & str, PositionFeedbackMode & out)
{
  if (str == "unwrap") {
    out = PositionFeedbackMode::kUnwrap;
    return true;
  }
  if (str == "velocity_integrate") {
    out = PositionFeedbackMode::kVelocityIntegrate;
    return true;
  }
  if (str == "hybrid") {
    out = PositionFeedbackMode::kHybrid;
    return true;
  }
  return false;
}

struct PositionEstimatorConfig
{
  PositionFeedbackMode mode{PositionFeedbackMode::kUnwrap};
  // Raw int16 count threshold (0.1 deg/LSB) at which a stalled reading while moving
  // is treated as firmware clamping/saturation.
  std::int16_t saturation_threshold{31900};
  // Output shaft velocity (rad/s) above which a flat reading at the rail counts as clamped.
  double velocity_deadband_rad_s{0.05};
  // Upper bound on integration timestep to guard against clock jumps or long pauses.
  double max_dt_s{0.5};
};

// Continuous output-shaft angle estimator (radians) supporting wrapping AND clamping firmware.
class PositionEstimator
{
public:
  explicit PositionEstimator(const PositionEstimatorConfig & cfg = {})
  : cfg_(cfg) {}

  void set_config(const PositionEstimatorConfig & cfg) { cfg_ = cfg; }
  const PositionEstimatorConfig & config() const { return cfg_; }

  // Reset the estimator. When anchor_to_origin is true (e.g. immediately after SET_ORIGIN),
  // the angle is pinned to initial_angle_rad and the next frame updates from raw=0.
  void reset(double initial_angle_rad = 0.0, bool anchor_to_origin = false)
  {
    unwrapper_.reset();
    saturated_ = false;
    prev_vel_rad_s_ = 0.0;
    angle_rad_ = initial_angle_rad;
    if (anchor_to_origin) {
      initialized_ = true;
      prev_raw_ = 0;
      unwrapper_.initialized = true;
      unwrapper_.prev_raw = 0;
      unwrapper_.counts = initial_angle_rad / kCountsToRad;
    } else {
      initialized_ = false;
      prev_raw_ = 0;
    }
  }

  // Update the output-shaft position estimate (radians) from one status frame.
  // pos_raw: int16 in 0.1 deg units.
  // vel_out_rad_s: measured output-shaft angular velocity in rad/s.
  // dt_s: elapsed seconds since the previous update.
  double update(std::int16_t pos_raw, double vel_out_rad_s, double dt_s)
  {
    const double clamped_dt = std::clamp(dt_s, 0.0, cfg_.max_dt_s);

    switch (cfg_.mode) {
      case PositionFeedbackMode::kUnwrap: {
        angle_rad_ = unwrapper_.update(pos_raw) * kCountsToRad;
        initialized_ = true;
        prev_raw_ = pos_raw;
        prev_vel_rad_s_ = vel_out_rad_s;
        return angle_rad_;
      }

      case PositionFeedbackMode::kVelocityIntegrate: {
        if (!initialized_) {
          initialized_ = true;
          angle_rad_ = static_cast<double>(pos_raw) * kCountsToRad;
          prev_raw_ = pos_raw;
          prev_vel_rad_s_ = vel_out_rad_s;
          return angle_rad_;
        }
        angle_rad_ += 0.5 * (prev_vel_rad_s_ + vel_out_rad_s) * clamped_dt;
        prev_raw_ = pos_raw;
        prev_vel_rad_s_ = vel_out_rad_s;
        return angle_rad_;
      }

      case PositionFeedbackMode::kHybrid: {
        if (!initialized_) {
          initialized_ = true;
          prev_raw_ = pos_raw;
          prev_vel_rad_s_ = vel_out_rad_s;
          angle_rad_ = static_cast<double>(pos_raw) * kCountsToRad;
          saturated_ = false;
          return angle_rad_;
        }

        const bool near_rail = std::abs(static_cast<int>(pos_raw)) >= cfg_.saturation_threshold;
        const bool moving = std::abs(vel_out_rad_s) > cfg_.velocity_deadband_rad_s;

        if (!saturated_) {
          // If the raw position sits pinned at the rail while velocity is non-zero,
          // the firmware is saturating rather than wrapping.
          if (near_rail && pos_raw == prev_raw_ && moving) {
            saturated_ = true;
            angle_rad_ += 0.5 * (prev_vel_rad_s_ + vel_out_rad_s) * clamped_dt;
          } else {
            const std::int32_t delta_counts = unwrap_position_delta(prev_raw_, pos_raw);
            angle_rad_ += static_cast<double>(delta_counts) * kCountsToRad;
          }
        } else {
          angle_rad_ += 0.5 * (prev_vel_rad_s_ + vel_out_rad_s) * clamped_dt;
          // Once the motor returns inside the unsaturated window and raw counts move again,
          // re-anchor directly to the exact encoder reading to eliminate any integration drift.
          if (!near_rail && pos_raw != prev_raw_) {
            saturated_ = false;
            angle_rad_ = static_cast<double>(pos_raw) * kCountsToRad;
          }
        }

        prev_raw_ = pos_raw;
        prev_vel_rad_s_ = vel_out_rad_s;
        return angle_rad_;
      }
    }

    return angle_rad_;
  }

  double angle_rad() const { return angle_rad_; }
  bool is_initialized() const { return initialized_; }
  bool is_saturated() const { return saturated_; }

private:
  PositionEstimatorConfig cfg_{};
  PositionUnwrapper unwrapper_{};
  bool initialized_{false};
  bool saturated_{false};
  std::int16_t prev_raw_{0};
  double prev_vel_rad_s_{0.0};
  double angle_rad_{0.0};
};

}  // namespace cubemars_hardware

#endif  // CUBEMARS_HARDWARE__POSITION_ESTIMATOR_HPP_
