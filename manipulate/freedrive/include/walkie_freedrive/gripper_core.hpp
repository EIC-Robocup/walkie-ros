// Gripper freedrive for one OpenArm hand (no ROS): a clutch. The fingers stay where you put them, an
// object stays squeezed, and the hand gives way only above a set force.
//
// Units are the gripper motor's: phi [rad] is the opening angle (0 = closed), torque [N.m] is positive
// when it closes. Output: tau = kp*(phi - phi_des) + kd*(dphi) + tau_ff, i.e. the Damiao MIT command.
#pragma once

#include <string>
#include <vector>

namespace walkie_freedrive
{

struct GripperParams
{
  // MOVE: a spring that is dragged along above move_torque
  double move_torque = 0.5;       // N.m to push the fingers by hand (plus the gripper's own friction)
  double move_kp = 10.0;          // N.m/rad
  double move_kd = 0.3;           // N.m.s/rad
  // GRIP
  double grip_torque = 0.8;       // N.m for an object you close the fingers onto by hand
  double grip_scale = 1.0;        // grip = grip_scale * torque the gripper used before freedrive
  double grip_torque_min = 0.4;   // N.m
  double grip_torque_max = 3.0;   // N.m (DM4310 rated torque)
  double break_ratio = 1.8;       // opens above break_ratio * grip torque (at least grip + 0.5 N.m)
  double release_travel = 0.0715; // rad (3 mm) opened against the grip -> let go
  double contact_torque = 0.25;   // N.m of closing torque at the start that counts as holding an object
  // finding an object after you close the fingers
  double probe_torque = 0.5;      // N.m
  double probe_travel = 0.0715;   // rad (3 mm)
  double probe_speed = 0.24;      // rad/s (10 mm/s)

  bool set(const std::string & name, double value);   // false if unknown, not finite or negative
  double get(const std::string & name) const;
  static const std::vector<std::string> & names();
};

enum class GripperPhase : int { kMove = 0, kProbe = 1, kGrip = 2 };
const char * gripper_phase_name(GripperPhase p);

struct GripperCommand
{
  double kp = 0.0, kd = 0.0, phi_des = 0.0, tau_ff = 0.0;
};

class GripperCore
{
public:
  // phi_max: fully open. tau0: closing torque the motor applies right now.
  void start(double phi, double dphi, double tau0, double phi_max);
  void update(double dt, double phi, double dphi, GripperCommand & out);

  GripperPhase phase() const {return phase_;}
  double grip_torque() const;     // squeeze in GRIP, after scaling and limits
  double grip_kp() const;         // stiffness against opening, from the grip torque
  double grip_kd() const;
  GripperParams & params() {return p_;}

private:
  void enter_move(double phi, double carry);
  void enter_grip(double phi, double from_torque);

  GripperParams p_;
  GripperPhase phase_ = GripperPhase::kMove;
  double phi_max_ = 1.0472;
  double base_torque_ = 0.0;      // torque found at the start, 0 = use grip_torque
  double phi_des_ = 0.0;          // MOVE/PROBE spring anchor
  double ref_ = 0.0;              // GRIP: opening is measured from here
  double entry_ = 0.0;            // phi when GRIP / PROBE began
  double t_ = 0.0;                // s in this phase
  double timer_ = 0.0;            // still / contact / release timer
  double torque_ = 0.0;           // GRIP: ramped squeeze
  double carry_ = 0.0;            // MOVE: rest of the break torque, fades out
  double peak_ = 0.0, valley_ = 0.0;  // MOVE: most open / most closed phi since the last stop
  double armed_ = 0.0, armed_from_ = 0.0;  // MOVE: s left to notice a push back, phi before closing
  bool closing_ = false;          // MOVE: the last hand motion closed the fingers
};

}  // namespace walkie_freedrive
