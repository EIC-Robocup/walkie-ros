#include "walkie_freedrive/freedrive_core.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace walkie_freedrive
{

MotorLimits motor_limits(int joint_number)
{
  // OpenArm_v10HW DEFAULT_MOTOR_TYPES: DM8009 x2, DM4340 x2, DM4310 x3
  if (joint_number <= 2) {
    return {12.5, 45.0, 54.0};
  }
  if (joint_number <= 4) {
    return {12.5, 8.0, 28.0};
  }
  return {12.5, 30.0, 10.0};
}

namespace
{
struct ScalarField
{
  const char * name;
  double Params::*field;
};
const ScalarField kScalars[] = {
  {"ramp_time", &Params::ramp_time},
  {"friction_alpha", &Params::friction_alpha},
  {"friction_eps", &Params::friction_eps},
  {"hold_kp_frac", &Params::hold_kp_frac},
  {"hold_v_idle", &Params::hold_v_idle},
  {"hold_t_idle", &Params::hold_t_idle},
  {"hold_release_delta", &Params::hold_release_delta},
  {"hold_v_release", &Params::hold_v_release},
  {"hold_ramp", &Params::hold_ramp},
  {"wall_margin", &Params::wall_margin},
  {"wall_k_frac", &Params::wall_k_frac},
};
struct ArrayField
{
  const char * name;
  std::array<double, kArmJoints> Params::*field;
};
const ArrayField kArrays[] = {
  {"kd_free", &Params::kd_free},
  {"friction_coulomb", &Params::friction_coulomb},
  {"friction_viscous", &Params::friction_viscous},
};
}  // namespace

bool Params::set(const std::string & name, double value)
{
  if (!std::isfinite(value)) {
    return false;
  }
  if (name == "hold_enabled") {
    hold_enabled = value != 0.0;
    return true;
  }
  for (const auto & f : kScalars) {
    if (name == f.name) {
      if (value < 0.0) {
        return false;
      }
      this->*f.field = value;
      return true;
    }
  }
  return false;
}

bool Params::set_array(const std::string & name, const double * values, std::size_t n)
{
  if (n != static_cast<std::size_t>(kArmJoints)) {
    return false;
  }
  for (std::size_t i = 0; i < n; ++i) {
    if (!std::isfinite(values[i]) || values[i] < 0.0) {
      return false;
    }
  }
  for (const auto & f : kArrays) {
    if (name == f.name) {
      std::copy(values, values + n, (this->*f.field).begin());
      return true;
    }
  }
  return false;
}

double Params::get(const std::string & name) const
{
  if (name == "hold_enabled") {
    return hold_enabled ? 1.0 : 0.0;
  }
  for (const auto & f : kScalars) {
    if (name == f.name) {
      return this->*f.field;
    }
  }
  throw std::invalid_argument("unknown freedrive parameter: " + name);
}

const std::array<double, kArmJoints> * Params::get_array(const std::string & name) const
{
  for (const auto & f : kArrays) {
    if (name == f.name) {
      return &(this->*f.field);
    }
  }
  return nullptr;
}

const std::vector<std::string> & Params::scalar_names()
{
  static const std::vector<std::string> names = [] {
      std::vector<std::string> v{"hold_enabled"};
      for (const auto & f : kScalars) {
        v.emplace_back(f.name);
      }
      return v;
    }();
  return names;
}

const std::vector<std::string> & Params::array_names()
{
  static const std::vector<std::string> names = [] {
      std::vector<std::string> v;
      for (const auto & f : kArrays) {
        v.emplace_back(f.name);
      }
      return v;
    }();
  return names;
}

const char * phase_name(Phase p)
{
  switch (p) {
    case Phase::kPosition: return "POSITION";
    case Phase::kRampIn: return "RAMP_IN";
    case Phase::kFree: return "FREE";
    case Phase::kHold: return "HOLD";
    case Phase::kRampOut: return "RAMP_OUT";
  }
  return "UNKNOWN";
}

void FreedriveCore::configure(
  const std::vector<int> & joint_numbers, const std::vector<double> & kp_pos,
  const std::vector<double> & kd_pos, const std::vector<double> & lower,
  const std::vector<double> & upper)
{
  n_ = joint_numbers.size();
  if (kp_pos.size() != n_ || kd_pos.size() != n_ || lower.size() != n_ || upper.size() != n_) {
    throw std::invalid_argument("freedrive: joint, gain and limit vectors differ in size");
  }
  idx_.resize(n_);
  t_max_.resize(n_);
  for (std::size_t i = 0; i < n_; ++i) {
    if (joint_numbers[i] < 1 || joint_numbers[i] > kArmJoints) {
      throw std::invalid_argument("freedrive: joint numbers must be 1..7");
    }
    idx_[i] = joint_numbers[i] - 1;
    t_max_[i] = motor_limits(joint_numbers[i]).t_max;
  }
  kp_pos_ = kp_pos;
  kd_pos_ = kd_pos;
  lower_ = lower;
  upper_ = upper;
  q_latch_.assign(n_, 0.0);
  q_hold_.assign(n_, 0.0);
  fric_.assign(n_, 0.0);
  wall_.assign(n_, 0.0);
}

void FreedriveCore::start(const double * q)
{
  std::copy(q, q + n_, q_hold_.begin());
  std::copy(q, q + n_, q_latch_.begin());
  enabled_ = enabled_request_ = false;
  holding_ = false;
  s_ = h_ = idle_ = 0.0;
}

double FreedriveCore::approach(double x, double goal, double step)
{
  return x < goal ? std::min(x + step, goal) : std::max(x - step, goal);
}

Phase FreedriveCore::phase() const
{
  if (enabled_) {
    if (s_ < 1.0) {
      return Phase::kRampIn;
    }
    return holding_ ? Phase::kHold : Phase::kFree;
  }
  return s_ > 0.0 ? Phase::kRampOut : Phase::kPosition;
}

void FreedriveCore::update(
  double dt, const double * q, const double * dq, Command & out, const double * tau_extra)
{
  const Params & p = params_;
  out.kp.resize(n_);
  out.kd.resize(n_);
  out.q.resize(n_);
  out.dq.resize(n_);
  out.tau.resize(n_);
  dt = std::max(dt, 0.0);

  if (enabled_request_ != enabled_) {
    enabled_ = enabled_request_;
    if (enabled_) {   // freedrive: position gains fade out around the current pose
      std::copy(q, q + n_, q_latch_.begin());
      holding_ = false;
      idle_ = 0.0;
    } else {          // position: hold where the arm is now
      std::copy(q, q + n_, q_hold_.begin());
      holding_ = false;
    }
  }

  const double goal = enabled_ ? 1.0 : 0.0;
  s_ = p.ramp_time <= 0.0 ? goal : approach(s_, goal, dt / p.ramp_time);

  double speed = 0.0;
  for (std::size_t i = 0; i < n_; ++i) {
    speed = std::max(speed, std::abs(dq[i]));
  }
  if (enabled_ && s_ >= 1.0 && p.hold_enabled) {
    if (!holding_) {
      idle_ = speed < p.hold_v_idle ? idle_ + dt : 0.0;
      if (idle_ >= p.hold_t_idle) {
        holding_ = true;
        std::copy(q, q + n_, q_latch_.begin());
      }
    } else {
      double away = 0.0;
      for (std::size_t i = 0; i < n_; ++i) {
        away = std::max(away, std::abs(q[i] - q_latch_[i]));
      }
      if (away > p.hold_release_delta || speed > p.hold_v_release) {
        holding_ = false;
        idle_ = 0.0;
      }
    }
  } else {
    holding_ = false;
    idle_ = 0.0;
  }
  const double hgoal = holding_ ? 1.0 : 0.0;
  const double hstep = dt / std::max(p.hold_ramp, 1e-3) * (hgoal > h_ ? 1.0 : 4.0);
  h_ = approach(h_, hgoal, hstep);

  const double eps = std::max(p.friction_eps, 1e-6);
  for (std::size_t i = 0; i < n_; ++i) {
    const int j = idx_[i];
    const double kp_hold = p.hold_kp_frac * kp_pos_[i] * h_;
    out.kp[i] = (1.0 - s_) * kp_pos_[i] + s_ * kp_hold;
    out.kd[i] = (1.0 - s_) * kd_pos_[i] + s_ * p.kd_free[j];
    out.q[i] = enabled_ ? q_latch_[i] : q_hold_[i];
    out.dq[i] = 0.0;

    fric_[i] = p.friction_alpha *
      (p.friction_coulomb[j] * std::tanh(dq[i] / eps) + p.friction_viscous[j] * dq[i]);
    const double lo = lower_[i] + p.wall_margin;
    const double hi = upper_[i] - p.wall_margin;
    const double k_wall = p.wall_k_frac * kp_pos_[i];
    wall_[i] = q[i] > hi ? -k_wall * (q[i] - hi) : (q[i] < lo ? k_wall * (lo - q[i]) : 0.0);
    const double extra = tau_extra ? tau_extra[i] : 0.0;
    out.tau[i] = std::clamp(s_ * (fric_[i] + wall_[i] + extra), -t_max_[i], t_max_[i]);
  }
}

}  // namespace walkie_freedrive
