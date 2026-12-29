// Copyright 2025 Enactic, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "openarm_hardware/v10_simple_hardware.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <limits>
#include <thread>
#include <vector>

#include "hardware_interface/types/hardware_interface_type_values.hpp"
#include "rclcpp/logging.hpp"
#include "rclcpp/rclcpp.hpp"

namespace openarm_hardware {

namespace {
bool motor_has_telemetry(const openarm::damiao_motor::Motor& motor) {
  return motor.get_state_tmos() != 0 || motor.get_state_trotor() != 0 ||
         motor.get_position() != 0.0 || motor.get_velocity() != 0.0 ||
         motor.get_torque() != 0.0;
}
}  // namespace

OpenArm_v10HW::OpenArm_v10HW() = default;

bool OpenArm_v10HW::parse_config(const hardware_interface::HardwareInfo& info) {
  // Parse CAN interface (default: can0)
  auto it = info.hardware_parameters.find("can_interface");
  can_interface_ = (it != info.hardware_parameters.end()) ? it->second : "can0";

  // Parse arm prefix (default: empty for single arm, "left_" or "right_" for
  // bimanual)
  it = info.hardware_parameters.find("arm_prefix");
  arm_prefix_ = (it != info.hardware_parameters.end()) ? it->second : "";

  // Parse gripper enable (default: true for V10)
  it = info.hardware_parameters.find("hand");
  if (it == info.hardware_parameters.end()) {
    hand_ = true;  // Default to true for V10
  } else {
    // Handle both "true"/"True" and "false"/"False"
    std::string value = it->second;
    std::transform(value.begin(), value.end(), value.begin(), ::tolower);
    hand_ = (value == "true");
  }

  // Parse CAN-FD enable (default: true for V10)
  it = info.hardware_parameters.find("can_fd");
  if (it == info.hardware_parameters.end()) {
    can_fd_ = true;  // Default to true for V10
  } else {
    // Handle both "true"/"True" and "false"/"False"
    std::string value = it->second;
    std::transform(value.begin(), value.end(), value.begin(), ::tolower);
    can_fd_ = (value == "true");
  }

  // Parse control gains
  for (size_t i = 1; i <= ARM_DOF; ++i) {
    it = info.hardware_parameters.find("kp" + std::to_string(i));
    if (it != info.hardware_parameters.end()) {
      kp_[i - 1] = std::stod(it->second);
    }
    it = info.hardware_parameters.find("kd" + std::to_string(i));
    if (it != info.hardware_parameters.end()) {
      kd_[i - 1] = std::stod(it->second);
    }
  }

  if (hand_) {
    it = info.hardware_parameters.find("kp_hand");
    if (it != info.hardware_parameters.end()) {
      gripper_kp_ = std::stod(it->second);
    }
    it = info.hardware_parameters.find("kd_hand");
    if (it != info.hardware_parameters.end()) {
      gripper_kd_ = std::stod(it->second);
    }
  }

  // Optional startup kp ramp duration (s) to avoid torque snap on enable.
  it = info.hardware_parameters.find("startup_kp_ramp_s");
  if (it != info.hardware_parameters.end()) {
    startup_kp_ramp_s_ = std::max(0.0, std::stod(it->second));
  }

  // Parse KDL dynamics-compensation parameters (all optional).
  it = info.hardware_parameters.find("urdf_path");
  urdf_path_ = (it != info.hardware_parameters.end()) ? it->second : "";

  it = info.hardware_parameters.find("kdl_start_link");
  kdl_start_link_ = (it != info.hardware_parameters.end())
                        ? it->second
                        : ("openarm_" + arm_prefix_ + "link0");

  it = info.hardware_parameters.find("kdl_end_link");
  kdl_end_link_ = (it != info.hardware_parameters.end())
                      ? it->second
                      : ("openarm_" + arm_prefix_ + "link7");

  it = info.hardware_parameters.find("gravity_x");
  if (it != info.hardware_parameters.end()) gravity_x_ = std::stod(it->second);
  it = info.hardware_parameters.find("gravity_y");
  if (it != info.hardware_parameters.end()) gravity_y_ = std::stod(it->second);
  it = info.hardware_parameters.find("gravity_z");
  if (it != info.hardware_parameters.end()) gravity_z_ = std::stod(it->second);

  it = info.hardware_parameters.find("gravity_compensation");
  if (it != info.hardware_parameters.end()) {
    std::string value = it->second;
    std::transform(value.begin(), value.end(), value.begin(), ::tolower);
    gravity_comp_enabled_ = (value == "true");
  } else {
    gravity_comp_enabled_ = true;  // default on when dynamics is available
  }

  it = info.hardware_parameters.find("coriolis_compensation");
  if (it != info.hardware_parameters.end()) {
    std::string value = it->second;
    std::transform(value.begin(), value.end(), value.begin(), ::tolower);
    coriolis_comp_enabled_ = (value == "true");
  } else {
    coriolis_comp_enabled_ = false;  // off by default; can be noisy
  }

  RCLCPP_INFO(rclcpp::get_logger("OpenArm_v10HW"),
              "Configuration: CAN=%s, arm_prefix=%s, hand=%s, can_fd=%s",
              can_interface_.c_str(), arm_prefix_.c_str(),
              hand_ ? "enabled" : "disabled", can_fd_ ? "enabled" : "disabled");
  RCLCPP_INFO(rclcpp::get_logger("OpenArm_v10HW"),
              "Dynamics: chain=%s -> %s, g=(%.3f, %.3f, %.3f), "
              "gravity_comp=%s, coriolis_comp=%s",
              kdl_start_link_.c_str(), kdl_end_link_.c_str(), gravity_x_,
              gravity_y_, gravity_z_, gravity_comp_enabled_ ? "on" : "off",
              coriolis_comp_enabled_ ? "on" : "off");
  return true;
}

void OpenArm_v10HW::generate_joint_names() {
  joint_names_.clear();
  // TODO: read from urdf properly and sort in the future.
  // Currently, the joint names are hardcoded for order consistency to align
  // with hardware. Generate arm joint names: openarm_{arm_prefix}joint{N}
  for (size_t i = 1; i <= ARM_DOF; ++i) {
    std::string joint_name =
        "openarm_" + arm_prefix_ + "joint" + std::to_string(i);
    joint_names_.push_back(joint_name);
  }

  // Generate gripper joint name if enabled
  if (hand_) {
    std::string gripper_joint_name = "openarm_" + arm_prefix_ + "finger_joint1";
    joint_names_.push_back(gripper_joint_name);
    RCLCPP_INFO(rclcpp::get_logger("OpenArm_v10HW"), "Added gripper joint: %s",
                gripper_joint_name.c_str());
  } else {
    RCLCPP_INFO(rclcpp::get_logger("OpenArm_v10HW"),
                "Gripper joint NOT added because hand_=false");
  }

  RCLCPP_INFO(rclcpp::get_logger("OpenArm_v10HW"),
              "Generated %zu joint names for arm prefix '%s'",
              joint_names_.size(), arm_prefix_.c_str());
}

hardware_interface::CallbackReturn OpenArm_v10HW::on_init(
    const hardware_interface::HardwareInfo& info) {
  if (hardware_interface::SystemInterface::on_init(info) !=
      CallbackReturn::SUCCESS) {
    return CallbackReturn::ERROR;
  }
  // Parse configuration
  if (!parse_config(info)) {
    return CallbackReturn::ERROR;
  }

  // Generate joint names based on arm prefix
  generate_joint_names();

  // Validate joint count (7 arm joints + optional gripper)
  size_t expected_joints = ARM_DOF + (hand_ ? 1 : 0);
  if (joint_names_.size() != expected_joints) {
    RCLCPP_ERROR(rclcpp::get_logger("OpenArm_v10HW"),
                 "Generated %zu joint names, expected %zu", joint_names_.size(),
                 expected_joints);
    return CallbackReturn::ERROR;
  }

  // Initialize OpenArm with configurable CAN-FD setting
  RCLCPP_INFO(rclcpp::get_logger("OpenArm_v10HW"),
              "Initializing OpenArm on %s with CAN-FD %s...",
              can_interface_.c_str(), can_fd_ ? "enabled" : "disabled");
  openarm_ =
      std::make_unique<openarm::can::socket::OpenArm>(can_interface_, can_fd_);

  // Initialize arm motors with V10 defaults
  openarm_->init_arm_motors(DEFAULT_MOTOR_TYPES, DEFAULT_SEND_CAN_IDS,
                            DEFAULT_RECV_CAN_IDS);

  // Initialize gripper if enabled
  if (hand_) {
    RCLCPP_INFO(rclcpp::get_logger("OpenArm_v10HW"), "Initializing gripper...");
    openarm_->init_gripper_motor(DEFAULT_GRIPPER_MOTOR_TYPE,
                                 DEFAULT_GRIPPER_SEND_CAN_ID,
                                 DEFAULT_GRIPPER_RECV_CAN_ID);
  }

  // Initialize state and command vectors based on generated joint count.
  // Commands start as NaN until on_activate() seeds them from verified motor
  // positions so an uninitialized buffer can never snap joints to 0.0.
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const size_t total_joints = joint_names_.size();
  pos_commands_.assign(total_joints, nan);
  vel_commands_.assign(total_joints, 0.0);
  tau_commands_.assign(total_joints, 0.0);
  pos_states_.assign(total_joints, 0.0);
  vel_states_.assign(total_joints, 0.0);
  tau_states_.assign(total_joints, 0.0);
  hold_positions_.assign(total_joints, nan);
  activated_ = false;

  // Initialize KDL dynamics for gravity / coriolis compensation. Prefer the
  // URDF embedded in HardwareInfo (provided by ros2_control), fall back to a
  // file path if the user configured one. Any failure here is non-fatal -- we
  // simply skip the feedforward torque.
  dynamics_ = std::make_unique<Dynamics>(urdf_path_, kdl_start_link_,
                                          kdl_end_link_);
  dynamics_->SetGravity(gravity_x_, gravity_y_, gravity_z_);

  bool dynamics_ok = false;
  if (!info.original_xml.empty()) {
    dynamics_ok = dynamics_->InitFromString(info.original_xml);
  }
  if (!dynamics_ok && !urdf_path_.empty()) {
    dynamics_ok = dynamics_->Init();
  }

  if (!dynamics_ok) {
    RCLCPP_WARN(rclcpp::get_logger("OpenArm_v10HW"),
                "Failed to initialize KDL dynamics (chain %s -> %s). "
                "Gravity / coriolis compensation will be disabled.",
                kdl_start_link_.c_str(), kdl_end_link_.c_str());
    dynamics_.reset();
    gravity_comp_enabled_ = false;
    coriolis_comp_enabled_ = false;
  } else if (dynamics_->GetNrOfJoints() != ARM_DOF) {
    RCLCPP_WARN(rclcpp::get_logger("OpenArm_v10HW"),
                "KDL chain has %zu joints, expected %zu. Disabling dynamics "
                "compensation to avoid undefined behavior.",
                dynamics_->GetNrOfJoints(), ARM_DOF);
    dynamics_.reset();
    gravity_comp_enabled_ = false;
    coriolis_comp_enabled_ = false;
  } else {
    gravity_torque_.assign(ARM_DOF, 0.0);
    coriolis_torque_.assign(ARM_DOF, 0.0);
    RCLCPP_INFO(rclcpp::get_logger("OpenArm_v10HW"),
                "KDL dynamics initialized with %zu joints.",
                dynamics_->GetNrOfJoints());
  }

  RCLCPP_INFO(rclcpp::get_logger("OpenArm_v10HW"),
              "OpenArm V10 Simple HW initialized successfully");

  return CallbackReturn::SUCCESS;
}

hardware_interface::CallbackReturn OpenArm_v10HW::on_configure(
    const rclcpp_lifecycle::State& /*previous_state*/) {
  // Query initial state while motors remain disabled.
  openarm_->set_callback_mode_all(openarm::damiao_motor::CallbackMode::STATE);
  openarm_->refresh_all();
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  openarm_->recv_all(2000);
  sync_states_from_motors();

  return CallbackReturn::SUCCESS;
}

std::vector<hardware_interface::StateInterface>
OpenArm_v10HW::export_state_interfaces() {
  std::vector<hardware_interface::StateInterface> state_interfaces;
  for (size_t i = 0; i < joint_names_.size(); ++i) {
    state_interfaces.emplace_back(hardware_interface::StateInterface(
        joint_names_[i], hardware_interface::HW_IF_POSITION, &pos_states_[i]));
    state_interfaces.emplace_back(hardware_interface::StateInterface(
        joint_names_[i], hardware_interface::HW_IF_VELOCITY, &vel_states_[i]));
    state_interfaces.emplace_back(hardware_interface::StateInterface(
        joint_names_[i], hardware_interface::HW_IF_EFFORT, &tau_states_[i]));
  }

  return state_interfaces;
}

std::vector<hardware_interface::CommandInterface>
OpenArm_v10HW::export_command_interfaces() {
  std::vector<hardware_interface::CommandInterface> command_interfaces;
  // TODO: consider exposing only needed interfaces to avoid undefined behavior.
  for (size_t i = 0; i < joint_names_.size(); ++i) {
    command_interfaces.emplace_back(hardware_interface::CommandInterface(
        joint_names_[i], hardware_interface::HW_IF_POSITION,
        &pos_commands_[i]));
    command_interfaces.emplace_back(hardware_interface::CommandInterface(
        joint_names_[i], hardware_interface::HW_IF_VELOCITY,
        &vel_commands_[i]));
    command_interfaces.emplace_back(hardware_interface::CommandInterface(
        joint_names_[i], hardware_interface::HW_IF_EFFORT, &tau_commands_[i]));
  }

  return command_interfaces;
}

hardware_interface::CallbackReturn OpenArm_v10HW::on_activate(
    const rclcpp_lifecycle::State& /*previous_state*/) {
  RCLCPP_INFO(rclcpp::get_logger("OpenArm_v10HW"), "Activating OpenArm V10...");
  openarm_->set_callback_mode_all(openarm::damiao_motor::CallbackMode::STATE);

  // Read and verify real positions for every motor BEFORE enabling torque so
  // joints hold their actual resting pose instead of jumping to 0.0.
  if (!refresh_and_verify_motors(/*timeout_ms=*/500)) {
    RCLCPP_ERROR(rclcpp::get_logger("OpenArm_v10HW"),
                 "Aborting activation on %s: did not receive initial state "
                 "from all motors",
                 can_interface_.c_str());
    return CallbackReturn::ERROR;
  }

  sync_states_from_motors();
  for (size_t i = 0; i < joint_names_.size(); ++i) {
    pos_commands_[i] = pos_states_[i];
    vel_commands_[i] = 0.0;
    tau_commands_[i] = 0.0;
    hold_positions_[i] = pos_states_[i];
  }
  activated_ = true;
  ramp_start_time_ = std::chrono::steady_clock::now();

  // Enable motors and immediately send a hold-current-position frame with
  // gravity feedforward (and kp=0 if startup soft-ramp is enabled).
  openarm_->enable_all();
  const double initial_kp_scale = (startup_kp_ramp_s_ > 0.0) ? 0.0 : 1.0;
  send_mit_commands(initial_kp_scale);
  openarm_->recv_all(2000);

  RCLCPP_INFO(rclcpp::get_logger("OpenArm_v10HW"),
              "OpenArm V10 activated (holding measured pose, kp_ramp=%.2fs)",
              startup_kp_ramp_s_);
  return CallbackReturn::SUCCESS;
}

hardware_interface::CallbackReturn OpenArm_v10HW::on_deactivate(
    const rclcpp_lifecycle::State& /*previous_state*/) {
  RCLCPP_INFO(rclcpp::get_logger("OpenArm_v10HW"),
              "Deactivating OpenArm V10...");

  activated_ = false;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  std::fill(pos_commands_.begin(), pos_commands_.end(), nan);
  std::fill(hold_positions_.begin(), hold_positions_.end(), nan);

  // Disable all motors (like full_arm.cpp exit)
  openarm_->disable_all();
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  openarm_->recv_all();

  RCLCPP_INFO(rclcpp::get_logger("OpenArm_v10HW"), "OpenArm V10 deactivated");
  return CallbackReturn::SUCCESS;
}

hardware_interface::return_type OpenArm_v10HW::read(
    const rclcpp::Time& /*time*/, const rclcpp::Duration& /*period*/) {
  // Receive all motor states
  openarm_->refresh_all();
  openarm_->recv_all();
  sync_states_from_motors();

  return hardware_interface::return_type::OK;
}

hardware_interface::return_type OpenArm_v10HW::write(
    const rclcpp::Time& /*time*/, const rclcpp::Duration& /*period*/) {
  if (!activated_) {
    return hardware_interface::return_type::OK;
  }

  double kp_scale = 1.0;
  if (startup_kp_ramp_s_ > 0.0) {
    const double elapsed_s = std::chrono::duration<double>(
                                 std::chrono::steady_clock::now() -
                                 ramp_start_time_)
                                 .count();
    kp_scale = std::clamp(elapsed_s / startup_kp_ramp_s_, 0.0, 1.0);
  }

  send_mit_commands(kp_scale);
  openarm_->recv_all(1000);
  return hardware_interface::return_type::OK;
}

void OpenArm_v10HW::sync_states_from_motors() {
  // Read arm joint states
  const auto& arm_motors = openarm_->get_arm().get_motors();
  for (size_t i = 0; i < ARM_DOF && i < arm_motors.size(); ++i) {
    pos_states_[i] = arm_motors[i].get_position();
    vel_states_[i] = arm_motors[i].get_velocity();
    tau_states_[i] = arm_motors[i].get_torque();
  }

  // Read gripper state if enabled
  if (hand_ && joint_names_.size() > ARM_DOF) {
    const auto& gripper_motors = openarm_->get_gripper().get_motors();
    if (!gripper_motors.empty()) {
      // TODO the mappings are approximates
      // Convert motor position (radians) to joint value (0-0.044m)
      double motor_pos = gripper_motors[0].get_position();
      pos_states_[ARM_DOF] = motor_radians_to_joint(motor_pos);

      // Velocity uses the same linear scale as position (the position map is a
      // pure scale through the origin, so its derivative is identical).
      vel_states_[ARM_DOF] =
          motor_radians_to_joint(gripper_motors[0].get_velocity());
      // Effort is the raw motor-frame torque (N*m at the motor), not scaled to
      // the linear joint.
      tau_states_[ARM_DOF] = gripper_motors[0].get_torque();
    }
  }
}

bool OpenArm_v10HW::refresh_and_verify_motors(int timeout_ms) {
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);

  // Always issue at least one fresh per-motor refresh even if telemetry was
  // seen earlier (e.g. during on_configure() or a prior activation cycle).
  const size_t expected_gripper = hand_ ? 1 : 0;
  std::vector<bool> arm_refreshed(ARM_DOF, false);
  std::vector<bool> gripper_refreshed(expected_gripper, false);

  while (true) {
    bool all_ok = true;

    for (size_t i = 0; i < ARM_DOF; ++i) {
      openarm_->get_arm().refresh_one(static_cast<int>(i));
      openarm_->recv_all(5000);
      const auto motor = openarm_->get_arm().get_motor(static_cast<int>(i));
      if (motor_has_telemetry(motor)) {
        arm_refreshed[i] = true;
      } else {
        all_ok = false;
      }
    }

    if (hand_) {
      openarm_->get_gripper().refresh_one(0);
      openarm_->recv_all(5000);
      const auto* gripper = openarm_->get_gripper().get_motor();
      if (gripper != nullptr && motor_has_telemetry(*gripper)) {
        gripper_refreshed[0] = true;
      } else {
        all_ok = false;
      }
    }

    if (all_ok) {
      return true;
    }

    if (std::chrono::steady_clock::now() >= deadline) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }

  for (size_t i = 0; i < ARM_DOF; ++i) {
    if (!arm_refreshed[i]) {
      RCLCPP_ERROR(rclcpp::get_logger("OpenArm_v10HW"),
                   "No telemetry from %s (recv CAN ID 0x%02X) on %s",
                   joint_names_[i].c_str(), DEFAULT_RECV_CAN_IDS[i],
                   can_interface_.c_str());
    }
  }
  if (hand_ && !gripper_refreshed[0]) {
    RCLCPP_ERROR(rclcpp::get_logger("OpenArm_v10HW"),
                 "No telemetry from %s (recv CAN ID 0x%02X) on %s",
                 joint_names_[ARM_DOF].c_str(), DEFAULT_GRIPPER_RECV_CAN_ID,
                 can_interface_.c_str());
  }
  return false;
}

void OpenArm_v10HW::send_mit_commands(double kp_scale) {
  // Compute gravity / coriolis feedforward torques from current measured state.
  // Using pos_states_ rather than pos_commands_ avoids fighting the controller
  // tracking error when the goal first changes.
  bool have_gravity = false;
  bool have_coriolis = false;
  if (dynamics_) {
    if (gravity_comp_enabled_) {
      dynamics_->GetGravity(pos_states_.data(), gravity_torque_.data());
      have_gravity = true;
    }
    if (coriolis_comp_enabled_) {
      dynamics_->GetCoriolis(pos_states_.data(), vel_states_.data(),
                             coriolis_torque_.data());
      have_coriolis = true;
    }
  }

  // Control arm motors with MIT control. Fall back to the seeded hold position
  // if a command interface is still NaN (e.g. before a controller activates).
  std::vector<openarm::damiao_motor::MITParam> arm_params;
  arm_params.reserve(ARM_DOF);
  for (size_t i = 0; i < ARM_DOF; ++i) {
    double q_cmd = pos_commands_[i];
    if (!std::isfinite(q_cmd)) {
      q_cmd = std::isfinite(hold_positions_[i]) ? hold_positions_[i]
                                                : pos_states_[i];
    } else {
      hold_positions_[i] = q_cmd;
    }
    const double dq_cmd = std::isfinite(vel_commands_[i]) ? vel_commands_[i] : 0.0;
    double tau_ff = std::isfinite(tau_commands_[i]) ? tau_commands_[i] : 0.0;
    if (have_gravity) tau_ff += gravity_torque_[i];
    if (have_coriolis) tau_ff += coriolis_torque_[i];
    arm_params.push_back(
        {kp_[i] * kp_scale, kd_[i], q_cmd, dq_cmd, tau_ff});
  }
  openarm_->get_arm().mit_control_all(arm_params);

  // Control gripper if enabled
  if (hand_ && joint_names_.size() > ARM_DOF) {
    // TODO the true mappings are unimplemented.
    double g_cmd = pos_commands_[ARM_DOF];
    if (!std::isfinite(g_cmd)) {
      g_cmd = std::isfinite(hold_positions_[ARM_DOF]) ? hold_positions_[ARM_DOF]
                                                      : pos_states_[ARM_DOF];
    } else {
      hold_positions_[ARM_DOF] = g_cmd;
    }
    double motor_command = joint_to_motor_radians(g_cmd);
    openarm_->get_gripper().mit_control_all(
        {{gripper_kp_ * kp_scale, gripper_kd_, motor_command, 0.0, 0.0}});
  }
}

// Gripper mapping helper functions
double OpenArm_v10HW::joint_to_motor_radians(double joint_value) {
  // Joint 0=closed -> motor 0 rad, Joint 0.044=open -> motor -1.0472 rad
  return (joint_value / GRIPPER_JOINT_0_POSITION) *
         GRIPPER_MOTOR_1_RADIANS;  // Scale from 0-0.044 to 0 to -1.0472
}

double OpenArm_v10HW::motor_radians_to_joint(double motor_radians) {
  // Motor 0 rad=closed -> joint 0, Motor -1.0472 rad=open -> joint 0.044
  return GRIPPER_JOINT_0_POSITION *
         (motor_radians /
          GRIPPER_MOTOR_1_RADIANS);  // Scale from 0 to -1.0472 to 0-0.044
}

}  // namespace openarm_hardware

#include "pluginlib/class_list_macros.hpp"

PLUGINLIB_EXPORT_CLASS(openarm_hardware::OpenArm_v10HW,
                       hardware_interface::SystemInterface)
