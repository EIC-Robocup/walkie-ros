// Freedrive control law for one OpenArm (no ROS). Used by FreedriveController on the robot and,
// through the C API in freedrive_core_c.cpp, by the MuJoCo simulation in simulation/freedrive_mujoco,
// so the simulated and the real arm run the same code.
//
// The output is a Damiao MIT command per joint, tau = kp*(q_des - q) + kd*(dq_des - dq) + tau_ff.
// tau here excludes gravity: OpenArm_v10HW adds its KDL g(q) to every effort command.
#pragma once

#include <array>
#include <cstddef>
#include <string>
#include <vector>

namespace walkie_freedrive
{

constexpr int kArmJoints = 7;

struct MotorLimits
{
  double p_max, v_max, t_max;
};

// Damiao limits of OpenArm v10 joint 1..7 (openarm_can dm_motor_constants.hpp).
MotorLimits motor_limits(int joint_number);

// Parameters, by joint number (1..7) where per joint. Names match the ROS parameters.
struct Params
{
  double ramp_time = 0.5;          // s, crossfade position gains <-> freedrive gains
  std::array<double, kArmJoints> kd_free{{0.8, 0.8, 0.5, 0.5, 0.15, 0.15, 0.15}};
  double friction_alpha = 0.3;     // fraction of friction_coulomb/viscous compensated
  double friction_eps = 0.05;      // rad/s, tanh(dq/eps) replaces sign(dq)
  std::array<double, kArmJoints> friction_coulomb{{0.4, 0.4, 0.6, 0.6, 0.12, 0.12, 0.12}};
  std::array<double, kArmJoints> friction_viscous{{0.05, 0.05, 0.08, 0.08, 0.02, 0.02, 0.02}};
  bool hold_enabled = true;        // idle hold: soft spring latches when the arm stops
  double hold_kp_frac = 0.10;      // hold kp = frac * position kp
  double hold_v_idle = 0.05;       // rad/s, all joints slower than this for hold_t_idle -> latch
  double hold_t_idle = 0.3;        // s
  double hold_release_delta = 0.08;  // rad from the latch -> release
  double hold_v_release = 0.25;    // rad/s on any joint -> release
  double hold_ramp = 0.2;          // s, hold spring fade-in (fade-out 4x faster)
  double wall_margin = 0.10;       // rad inside each joint limit where the soft wall starts
  double wall_k_frac = 0.25;       // wall stiffness = frac * position kp

  // Set a scalar (bools as 0/1) or a per-joint array (7 values) by name. False if unknown.
  bool set(const std::string & name, double value);
  bool set_array(const std::string & name, const double * values, std::size_t n);
  static const std::vector<std::string> & scalar_names();
  static const std::vector<std::string> & array_names();
  double get(const std::string & name) const;
  const std::array<double, kArmJoints> * get_array(const std::string & name) const;
};

enum class Phase : int
{
  kPosition = 0,  // position gains, holding where freedrive ended (or where it was activated)
  kRampIn = 1,
  kFree = 2,
  kHold = 3,      // freedrive, idle hold latched
  kRampOut = 4,
};

const char * phase_name(Phase p);

struct Command
{
  std::vector<double> kp, kd, q, dq, tau;
};

class FreedriveCore
{
public:
  // joint_numbers: 1..7 for each controlled joint (a fixed joint is simply left out).
  // kp_pos/kd_pos: the position-mode MIT gains (control_gains.yaml). lower/upper: joint limits.
  void configure(
    const std::vector<int> & joint_numbers, const std::vector<double> & kp_pos,
    const std::vector<double> & kd_pos, const std::vector<double> & lower,
    const std::vector<double> & upper);

  // Position phase, holding q (call on activation).
  void start(const double * q);
  // Request freedrive on/off; takes effect at the next update.
  void set_enabled(bool enabled) { enabled_request_ = enabled; }
  bool enabled() const { return enabled_; }

  // tau_extra (optional, per joint): torque added while in freedrive, e.g. the weight of a held object.
  void update(
    double dt, const double * q, const double * dq, Command & out,
    const double * tau_extra = nullptr);

  Phase phase() const;
  double blend() const { return s_; }
  bool holding() const { return holding_; }
  std::size_t size() const { return n_; }
  const std::vector<double> & friction() const { return fric_; }
  const std::vector<double> & wall() const { return wall_; }
  Params & params() { return params_; }
  const Params & params() const { return params_; }

private:
  static double approach(double x, double goal, double step);

  Params params_;
  std::size_t n_ = 0;
  std::vector<int> idx_;  // joint number - 1
  std::vector<double> kp_pos_, kd_pos_, lower_, upper_, t_max_;
  std::vector<double> q_latch_, q_hold_, fric_, wall_;
  bool enabled_ = false;
  bool enabled_request_ = false;
  bool holding_ = false;
  double s_ = 0.0;     // 0 = position gains, 1 = freedrive gains
  double h_ = 0.0;     // hold spring blend
  double idle_ = 0.0;  // s below hold_v_idle
};

}  // namespace walkie_freedrive
