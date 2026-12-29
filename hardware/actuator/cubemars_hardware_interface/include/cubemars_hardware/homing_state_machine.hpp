#ifndef CUBEMARS_HARDWARE__HOMING_STATE_MACHINE_HPP_
#define CUBEMARS_HARDWARE__HOMING_STATE_MACHINE_HPP_

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>

namespace cubemars_hardware
{

// CubeMars AK servo-mode SET_ORIGIN_HERE (mode 5) single-byte payloads:
//   0x00: temporary zero (cleared on power cycle; avoids NVM flash wear)
//   0x01: permanent zero (persisted to NVM flash)
//   0x02: restore factory zero
constexpr std::uint8_t kSetOriginTemporary = 0x00;
constexpr std::uint8_t kSetOriginPermanent = 0x01;
constexpr std::uint8_t kSetOriginRestore = 0x02;

inline bool parse_set_origin_mode(const std::string & mode, std::uint8_t & out)
{
  if (mode == "temporary") {
    out = kSetOriginTemporary;
    return true;
  }
  if (mode == "permanent") {
    out = kSetOriginPermanent;
    return true;
  }
  if (mode == "restore") {
    out = kSetOriginRestore;
    return true;
  }
  return false;
}

enum class HomingPhase : std::uint8_t
{
  kIdle = 0,
  kIdleSample,
  kBackoff,
  kBackoffSettle,
  kSearchStop,
  kBrake,
  kSettle,
  kSetOrigin,
  kOriginSettle,
  kHomed,
  kFailed,
};

inline const char * to_string(HomingPhase phase)
{
  switch (phase) {
    case HomingPhase::kIdle: return "IDLE";
    case HomingPhase::kIdleSample: return "IDLE_SAMPLE";
    case HomingPhase::kBackoff: return "BACKOFF";
    case HomingPhase::kBackoffSettle: return "BACKOFF_SETTLE";
    case HomingPhase::kSearchStop: return "SEARCH_STOP";
    case HomingPhase::kBrake: return "BRAKE";
    case HomingPhase::kSettle: return "SETTLE";
    case HomingPhase::kSetOrigin: return "SET_ORIGIN";
    case HomingPhase::kOriginSettle: return "ORIGIN_SETTLE";
    case HomingPhase::kHomed: return "HOMED";
    case HomingPhase::kFailed: return "FAILED";
  }
  return "UNKNOWN";
}

struct HomingConfig
{
  bool enabled{false};
  bool auto_home_on_activate{true};
  // Signed ERPM driving toward the hard stop (negative = upward on Walkie AK45-10 lift).
  double homing_erpm{-8500.0};
  // Rise in |I_q| above running search baseline that triggers hard-stop detection (A).
  double current_diff_limit_a{0.85};
  // Hard safety cap on |I_q| during backoff and search (A).
  double abs_current_cap_a{4.0};
  double idle_sample_s{0.9};
  double backoff_time_s{3.0};
  double backoff_settle_s{0.6};
  double search_settle_s{0.4};
  double baseline_window_s{0.5};
  double brake_time_s{0.1};
  double settle_time_s{0.3};
  double origin_settle_s{0.15};
  // Velocity stall check (ported from walkie-ros PR #69): if |ERPM| stays below
  // stall_vel_erpm for stall_timeout_s during SEARCH_STOP, abort homing.
  double stall_vel_erpm{500.0};
  double stall_timeout_s{1.5};
  // Overall safety timeout for SEARCH_STOP (fixes indefinite search).
  double max_search_duration_s{35.0};
  std::uint8_t set_origin_mode{kSetOriginTemporary};
};

enum class HomingActionType : std::uint8_t
{
  kNone = 0,
  kSendVelocityErpm,
  kSendZeroCurrent,
  kSendSetOrigin,
};

struct HomingStepOutput
{
  HomingActionType action{HomingActionType::kNone};
  double velocity_erpm{0.0};
  std::uint8_t set_origin_mode{kSetOriginTemporary};
  bool just_homed{false};
  bool just_failed{false};
  std::string message;
};

// Non-blocking current-rise homing state machine designed to run inside
// ros2_control's read()/write() cycle without blocking controller_manager.
class HomingStateMachine
{
public:
  explicit HomingStateMachine(const HomingConfig & cfg = {})
  : cfg_(cfg) {}

  void set_config(const HomingConfig & cfg) { cfg_ = cfg; }
  const HomingConfig & config() const { return cfg_; }

  void reset()
  {
    phase_ = HomingPhase::kIdle;
    phase_start_s_ = 0.0;
    last_moving_s_ = 0.0;
    sample_sum_ = 0.0;
    sample_count_ = 0;
    baseline_ready_ = false;
    baseline_a_ = 0.0;
  }

  void start(double now_s)
  {
    reset();
    phase_ = HomingPhase::kIdleSample;
    phase_start_s_ = now_s;
    last_moving_s_ = now_s;
  }

  HomingPhase phase() const { return phase_; }
  bool is_homed() const { return phase_ == HomingPhase::kHomed; }
  bool is_failed() const { return phase_ == HomingPhase::kFailed; }
  bool is_running() const
  {
    return phase_ != HomingPhase::kIdle &&
           phase_ != HomingPhase::kHomed &&
           phase_ != HomingPhase::kFailed;
  }
  double baseline_amps() const { return baseline_a_; }

  // Advance the homing sequence by one control tick.
  // current_a: measured motor q-axis current in amps.
  // vel_erpm: measured motor electrical RPM.
  // telemetry_valid: true once at least one valid status frame has been received.
  HomingStepOutput step(double now_s, double current_a, double vel_erpm, bool telemetry_valid)
  {
    HomingStepOutput out;
    const double elapsed = now_s - phase_start_s_;
    const double abs_i = std::abs(current_a);

    switch (phase_) {
      case HomingPhase::kIdle:
      case HomingPhase::kHomed:
        return out;

      case HomingPhase::kFailed:
        out.action = HomingActionType::kSendZeroCurrent;
        return out;

      case HomingPhase::kIdleSample: {
        out.action = HomingActionType::kSendVelocityErpm;
        out.velocity_erpm = 0.0;
        if (telemetry_valid) {
          sample_sum_ += abs_i;
          sample_count_++;
        }
        if (elapsed >= cfg_.idle_sample_s) {
          const double idle_avg = sample_count_ > 0 ? (sample_sum_ / sample_count_) : 0.0;
          if (idle_avg > cfg_.current_diff_limit_a) {
            out.message = "Idle current exceeds diff limit — likely already at hard stop; backing off";
          }
          transition(HomingPhase::kBackoff, now_s);
        }
        return out;
      }

      case HomingPhase::kBackoff: {
        if (telemetry_valid && abs_i > cfg_.abs_current_cap_a) {
          return fail("Backoff aborted: absolute current cap hit", out);
        }
        if (elapsed >= cfg_.backoff_time_s) {
          transition(HomingPhase::kBackoffSettle, now_s);
          out.action = HomingActionType::kSendVelocityErpm;
          out.velocity_erpm = 0.0;
          return out;
        }
        out.action = HomingActionType::kSendVelocityErpm;
        out.velocity_erpm = -cfg_.homing_erpm;
        return out;
      }

      case HomingPhase::kBackoffSettle: {
        out.action = HomingActionType::kSendVelocityErpm;
        out.velocity_erpm = 0.0;
        if (elapsed >= cfg_.backoff_settle_s) {
          transition(HomingPhase::kSearchStop, now_s);
          last_moving_s_ = now_s;
        }
        return out;
      }

      case HomingPhase::kSearchStop: {
        out.action = HomingActionType::kSendVelocityErpm;
        out.velocity_erpm = cfg_.homing_erpm;

        if (telemetry_valid && abs_i > cfg_.abs_current_cap_a) {
          return fail("Homing failed: absolute current cap hit during search", out);
        }

        if (telemetry_valid && std::abs(vel_erpm) > cfg_.stall_vel_erpm) {
          last_moving_s_ = now_s;
        } else if (cfg_.stall_timeout_s > 0.0 && (now_s - last_moving_s_) > cfg_.stall_timeout_s) {
          return fail("Homing failed: motor not moving (no power, disconnected CAN, or jammed)", out);
        }

        if (cfg_.max_search_duration_s > 0.0 && elapsed > cfg_.max_search_duration_s) {
          return fail("Homing failed: search exceeded max duration timeout", out);
        }

        if (elapsed < cfg_.search_settle_s) {
          return out;
        }

        if (elapsed < cfg_.search_settle_s + cfg_.baseline_window_s) {
          if (telemetry_valid) {
            sample_sum_ += abs_i;
            sample_count_++;
          }
          return out;
        }

        if (!baseline_ready_) {
          if (sample_count_ == 0) {
            return fail("Homing failed: no telemetry samples collected for current baseline", out);
          }
          baseline_a_ = sample_sum_ / static_cast<double>(sample_count_);
          baseline_ready_ = true;
        }

        if (telemetry_valid && (abs_i - baseline_a_) > cfg_.current_diff_limit_a) {
          transition(HomingPhase::kBrake, now_s);
          out.action = HomingActionType::kSendVelocityErpm;
          out.velocity_erpm = -cfg_.homing_erpm;
          out.message = "Hard stop detected by current rise";
        }
        return out;
      }

      case HomingPhase::kBrake: {
        if (elapsed >= cfg_.brake_time_s) {
          transition(HomingPhase::kSettle, now_s);
          out.action = HomingActionType::kSendVelocityErpm;
          out.velocity_erpm = 0.0;
          return out;
        }
        out.action = HomingActionType::kSendVelocityErpm;
        out.velocity_erpm = -cfg_.homing_erpm;
        return out;
      }

      case HomingPhase::kSettle: {
        out.action = HomingActionType::kSendVelocityErpm;
        out.velocity_erpm = 0.0;
        if (elapsed >= cfg_.settle_time_s) {
          transition(HomingPhase::kSetOrigin, now_s);
        }
        return out;
      }

      case HomingPhase::kSetOrigin: {
        out.action = HomingActionType::kSendSetOrigin;
        out.set_origin_mode = cfg_.set_origin_mode;
        transition(HomingPhase::kOriginSettle, now_s);
        return out;
      }

      case HomingPhase::kOriginSettle: {
        out.action = HomingActionType::kNone;
        if (elapsed >= cfg_.origin_settle_s) {
          transition(HomingPhase::kHomed, now_s);
          out.just_homed = true;
          out.message = "Homing succeeded; origin zeroed";
        }
        return out;
      }
    }

    return out;
  }

private:
  void transition(HomingPhase next, double now_s)
  {
    phase_ = next;
    phase_start_s_ = now_s;
    sample_sum_ = 0.0;
    sample_count_ = 0;
    baseline_ready_ = false;
  }

  HomingStepOutput fail(const char * reason, HomingStepOutput & out)
  {
    phase_ = HomingPhase::kFailed;
    out.action = HomingActionType::kSendZeroCurrent;
    out.just_failed = true;
    out.message = reason;
    return out;
  }

  HomingConfig cfg_{};
  HomingPhase phase_{HomingPhase::kIdle};
  double phase_start_s_{0.0};
  double last_moving_s_{0.0};
  double sample_sum_{0.0};
  int sample_count_{0};
  bool baseline_ready_{false};
  double baseline_a_{0.0};
};

// Post-homing command handover guard (adapted from Telelift-Logistics/cubemars_hardware).
// Prevents a sudden jump if the controller still holds a stale position command from before homing.
enum class HoldAction : std::uint8_t
{
  kKeep,     // Keep holding hold_target; ignore stale command
  kSnap,     // Controller command matches hold_target within tolerance; clear held_command
  kRelease,  // Controller sent a genuinely new target; hand control over
};

inline HoldAction command_hold_action(
  double command, double & held_command, double hold_target, double tolerance)
{
  if (std::isnan(command)) {
    return HoldAction::kKeep;
  }
  if (std::isfinite(hold_target) && std::abs(command - hold_target) < tolerance) {
    held_command = std::numeric_limits<double>::quiet_NaN();
    return HoldAction::kSnap;
  }
  if (!std::isnan(held_command) && command == held_command) {
    return HoldAction::kKeep;
  }
  return HoldAction::kRelease;
}

}  // namespace cubemars_hardware

#endif  // CUBEMARS_HARDWARE__HOMING_STATE_MACHINE_HPP_
