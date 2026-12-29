#include "walkie_freedrive/gripper_core.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace walkie_freedrive
{

namespace
{
constexpr double kStill = 0.08;          // rad/s (3 mm/s): slower counts as not moving
constexpr double kStillTime = 0.3;       // s still before the search for an object
constexpr double kMinClosing = 0.048;    // rad (2 mm) closed by hand that starts the search
constexpr double kContactTime = 0.15;    // s pushing without moving -> object
constexpr double kReleaseTime = 0.04;    // s beyond release_travel -> let go
constexpr double kClosed = 0.024;        // rad (1 mm): nothing between the fingers
constexpr double kLostTravel = 0.19;     // rad (8 mm) closed quickly -> the object is gone
constexpr double kLostSpeed = 0.6;       // rad/s (25 mm/s)
constexpr double kSettle = 2.0;          // s after GRIP starts in which the object may compress or spring back
constexpr double kSettleOpen = 0.36;     // rad (15 mm) opened while settling -> let go
constexpr double kRefFast = 0.24;        // rad/s, how fast ref_ follows closing while settling
constexpr double kRefSlow = 0.012;       // rad/s (0.5 mm/s) afterwards: a squeeze by hand does not move it
constexpr double kTorqueRamp = 3.0;      // N.m/s
constexpr double kCarryTime = 0.1;       // s
constexpr double kArmedTime = 3.0;       // s after closing by hand in which a push back means an object

struct Field { const char * name; double GripperParams::* ptr; };
const Field kFields[] = {
  {"move_torque", &GripperParams::move_torque}, {"move_kp", &GripperParams::move_kp},
  {"move_kd", &GripperParams::move_kd}, {"grip_torque", &GripperParams::grip_torque},
  {"grip_scale", &GripperParams::grip_scale}, {"grip_torque_min", &GripperParams::grip_torque_min},
  {"grip_torque_max", &GripperParams::grip_torque_max}, {"break_ratio", &GripperParams::break_ratio},
  {"release_travel", &GripperParams::release_travel}, {"contact_torque", &GripperParams::contact_torque},
  {"probe_torque", &GripperParams::probe_torque}, {"probe_travel", &GripperParams::probe_travel},
  {"probe_speed", &GripperParams::probe_speed},
};
}  // namespace

bool GripperParams::set(const std::string & name, double v)
{
  if (!std::isfinite(v) || v < 0.0) {return false;}
  if ((name == "move_kp" || name == "release_travel") && v < 1e-3) {return false;}
  for (const auto & f : kFields) {
    if (name == f.name) {this->*f.ptr = v; return true;}
  }
  return false;
}

double GripperParams::get(const std::string & name) const
{
  for (const auto & f : kFields) {
    if (name == f.name) {return this->*f.ptr;}
  }
  return std::numeric_limits<double>::quiet_NaN();
}

const std::vector<std::string> & GripperParams::names()
{
  static const std::vector<std::string> n = [] {
      std::vector<std::string> v;
      for (const auto & f : kFields) {v.push_back(f.name);}
      return v;
    }();
  return n;
}

const char * gripper_phase_name(GripperPhase p)
{
  return p == GripperPhase::kGrip ? "GRIP" : p == GripperPhase::kProbe ? "PROBE" : "MOVE";
}

double GripperCore::grip_torque() const
{
  const double t = base_torque_ > 0.0 ? base_torque_ * p_.grip_scale : p_.grip_torque;
  return std::min(std::max(t, p_.grip_torque_min), p_.grip_torque_max);
}

double GripperCore::grip_kp() const
{
  const double g = grip_torque();
  const double extra = std::max((p_.break_ratio - 1.0) * g, 0.5);
  return std::min(extra / p_.release_travel, 60.0);
}

double GripperCore::grip_kd() const
{
  return std::clamp(0.1 * std::sqrt(grip_kp()), 0.1, 1.0);   // constant damping ratio
}

void GripperCore::enter_move(double phi, double carry)
{
  phase_ = GripperPhase::kMove;
  phi_des_ = phi;
  t_ = timer_ = 0.0;
  carry_ = carry;
  peak_ = valley_ = phi;
  closing_ = false;
}

void GripperCore::enter_grip(double phi, double from_torque)
{
  phase_ = GripperPhase::kGrip;
  ref_ = entry_ = phi;
  torque_ = from_torque;
  t_ = timer_ = 0.0;
}

void GripperCore::start(double phi, double dphi, double tau0, double phi_max)
{
  phi_max_ = phi_max;
  base_torque_ = 0.0;
  armed_ = 0.0;
  if (tau0 >= p_.contact_torque && phi > kClosed && std::fabs(dphi) < kStill) {
    base_torque_ = tau0;
    enter_grip(phi, std::min(tau0, p_.grip_torque_max));
  } else {
    enter_move(phi, 0.0);
  }
}

void GripperCore::update(double dt, double phi, double dphi, GripperCommand & out)
{
  dt = std::clamp(dt, 0.0, 0.1);
  t_ += dt;

  if (phase_ == GripperPhase::kGrip) {
    const double goal = grip_torque();
    torque_ += std::clamp(goal - torque_, -kTorqueRamp * dt, kTorqueRamp * dt);
    if (phi < ref_) {
      ref_ = std::max(phi, ref_ - (t_ < kSettle ? kRefFast : kRefSlow) * dt);
    }
    // Closed by hand: a soft object springs back when the hand lets go. Not a pull to open.
    const bool settling = base_torque_ <= 0.0 && t_ < kSettle;
    if (settling && phi > ref_) {
      ref_ = std::max(std::min(phi, ref_ + kRefFast * dt), phi - p_.release_travel);
    }
    const double opened = phi - ref_;
    const bool pulled = settling ? phi - entry_ > kSettleOpen : opened > p_.release_travel;
    timer_ = pulled ? timer_ + dt : 0.0;
    if (timer_ >= kReleaseTime) {
      base_torque_ = 0.0;                         // the next object is a new one
      enter_move(phi, torque_);
      armed_ = 0.0;
    } else if (phi < kClosed || (entry_ - phi > kLostTravel && dphi < -kLostSpeed)) {
      base_torque_ = 0.0;
      enter_move(phi, 0.0);
    } else {
      // Below ref_ only the squeeze acts. Above it the spring resists opening.
      out = {opened > 0.0 ? grip_kp() : 0.0, grip_kd(), opened > 0.0 ? ref_ : phi, torque_};
      return;
    }
  }

  if (phase_ == GripperPhase::kProbe) {
    const double reach = p_.probe_torque / p_.move_kp;
    phi_des_ = std::max(std::max(phi_des_ - p_.probe_speed * dt, phi - reach), -reach);
    const bool pushing = phi - phi_des_ >= 0.95 * reach;
    timer_ = pushing && std::fabs(dphi) < kStill ? timer_ + dt : 0.0;
    if (phi < kClosed || entry_ - phi >= p_.probe_travel || phi - entry_ > 0.5 * p_.probe_travel) {
      enter_move(phi, 0.0);                       // nothing there, or you pulled it open
    } else if (timer_ >= kContactTime) {
      enter_grip(phi, p_.probe_torque);
      out = {0.0, grip_kd(), phi, torque_};
      return;
    } else {
      out = {p_.move_kp, p_.move_kd, phi_des_, 0.0};
      return;
    }
  }

  // MOVE
  const double drag = p_.move_torque / p_.move_kp;
  phi_des_ = std::clamp(std::clamp(phi_des_, phi - drag, phi + drag), 0.0, phi_max_);
  carry_ *= std::exp(-dt / kCarryTime);
  // Direction of the last hand motion of 2 mm or more; the bounce of a soft object is shorter.
  peak_ = std::max(peak_, phi);
  valley_ = std::min(valley_, phi);
  if (!closing_ && peak_ - phi > kMinClosing) {
    closing_ = true;
    valley_ = phi;
    armed_from_ = peak_;
    armed_ = kArmedTime;
  } else if (closing_ && phi - valley_ > kMinClosing) {
    closing_ = false;
    peak_ = phi;
  }
  timer_ = std::fabs(dphi) < kStill ? timer_ + dt : 0.0;
  armed_ = std::max(armed_ - dt, 0.0);
  const double push_back = p_.move_kp * (phi - phi_des_);
  if (armed_ > 0.0 && timer_ >= kContactTime && phi > kClosed && phi < armed_from_ - kMinClosing &&
    push_back >= std::min(p_.contact_torque, 0.8 * p_.move_torque))
  {
    // A soft object springs back once the hand lets go.
    armed_ = 0.0;
    enter_grip(phi, push_back);
    out = {0.0, grip_kd(), phi, torque_};
    return;
  }
  if (timer_ >= kStillTime) {
    if (closing_ && phi > kClosed) {
      phase_ = GripperPhase::kProbe;
      entry_ = phi;
      phi_des_ = std::min(phi_des_, phi);
      t_ = timer_ = 0.0;
    }
    closing_ = false;
    peak_ = valley_ = phi;
  }
  out = {p_.move_kp, p_.move_kd, phi_des_, carry_};
}

}  // namespace walkie_freedrive
