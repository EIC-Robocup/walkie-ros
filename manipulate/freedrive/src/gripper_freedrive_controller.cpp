#include "walkie_freedrive/gripper_freedrive_controller.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include "pluginlib/class_list_macros.hpp"
#include "urdf/model.h"

namespace walkie_freedrive
{

using controller_interface::CallbackReturn;
using controller_interface::interface_configuration_type;
using controller_interface::InterfaceConfiguration;

CallbackReturn GripperFreedriveController::on_init()
{
  const GripperParams d;
  auto_declare<std::string>("joint", "");
  auto_declare<double>("motor_rad_per_m", 1.0472 / 0.044);
  auto_declare<double>("state_publish_rate", 10.0);
  for (const auto & name : GripperParams::names()) {
    auto_declare<double>(name, d.get(name));
  }
  return CallbackReturn::SUCCESS;
}

InterfaceConfiguration GripperFreedriveController::command_interface_configuration() const
{
  return {interface_configuration_type::INDIVIDUAL,
    {joint_ + "/position", joint_ + "/effort", joint_ + "/kp", joint_ + "/kd"}};
}

InterfaceConfiguration GripperFreedriveController::state_interface_configuration() const
{
  return {interface_configuration_type::INDIVIDUAL,
    {joint_ + "/position", joint_ + "/velocity", joint_ + "/effort"}};
}

CallbackReturn GripperFreedriveController::on_configure(const rclcpp_lifecycle::State &)
{
  auto node = get_node();
  auto log = node->get_logger();
  joint_ = node->get_parameter("joint").as_string();
  rad_per_m_ = node->get_parameter("motor_rad_per_m").as_double();
  state_publish_rate_ = node->get_parameter("state_publish_rate").as_double();
  if (joint_.empty() || !(rad_per_m_ > 0.0)) {
    RCLCPP_ERROR(log, "parameter 'joint' is empty or 'motor_rad_per_m' is not positive");
    return CallbackReturn::ERROR;
  }
  GripperParams p;
  for (const auto & name : GripperParams::names()) {
    if (!p.set(name, node->get_parameter(name).as_double())) {
      RCLCPP_ERROR(log, "invalid value for %s", name.c_str());
      return CallbackReturn::ERROR;
    }
  }
  urdf::Model model;
  if (get_robot_description().empty() || !model.initString(get_robot_description())) {
    RCLCPP_ERROR(log, "no usable robot_description (needed for the finger limit)");
    return CallbackReturn::ERROR;
  }
  auto uj = model.getJoint(joint_);
  if (!uj || !uj->limits || uj->limits->upper <= 0.0) {
    RCLCPP_ERROR(log, "joint '%s' has no limits in the URDF", joint_.c_str());
    return CallbackReturn::ERROR;
  }
  upper_ = uj->limits->upper;
  {
    std::lock_guard<std::mutex> lock(params_mutex_);
    pending_ = p;
  }
  core_.params() = p;
  state_pub_ = node->create_publisher<std_msgs::msg::String>("~/state", rclcpp::SystemDefaultsQoS());
  rt_state_pub_ = std::make_unique<realtime_tools::RealtimePublisher<std_msgs::msg::String>>(
    state_pub_);
  params_cb_ = node->add_on_set_parameters_callback(
    [this](const std::vector<rclcpp::Parameter> & ps) {
      rcl_interfaces::msg::SetParametersResult r;
      r.successful = true;
      std::lock_guard<std::mutex> lock(params_mutex_);
      GripperParams next = pending_;
      for (const auto & prm : ps) {
        if (std::isnan(next.get(prm.get_name()))) {
          continue;     // not a parameter of the control law
        }
        if (prm.get_type() != rclcpp::ParameterType::PARAMETER_DOUBLE ||
          !next.set(prm.get_name(), prm.as_double()))
        {
          r.successful = false;
          r.reason = "invalid value for " + prm.get_name();
          return r;
        }
      }
      pending_ = next;
      dirty_ = true;
      return r;
    });
  return CallbackReturn::SUCCESS;
}

bool GripperFreedriveController::read_state(double & phi, double & dphi, double & tau)
{
  const auto p = state_interfaces_[kStPos].get_optional<double>();
  const auto v = state_interfaces_[kStVel].get_optional<double>();
  const auto e = state_interfaces_[kStEff].get_optional<double>();
  if (!p || !v || !e || !std::isfinite(*p) || !std::isfinite(*v) || !std::isfinite(*e) ||
    *p == 0.0)        // exactly 0.0: the motor sends no feedback
  {
    return false;
  }
  phi = *p * rad_per_m_;
  dphi = *v * rad_per_m_;
  tau = *e;
  return true;
}

double GripperFreedriveController::position_command() const
{
  const double squeeze = core_.phase() == GripperPhase::kGrip ? core_.grip_torque() : 0.0;
  return std::clamp((phi_ - squeeze / kp_pos_) / rad_per_m_, 0.0, upper_);
}

void GripperFreedriveController::write(const GripperCommand & c)
{
  (void)command_interfaces_[kPos].set_value(c.phi_des / rad_per_m_);
  (void)command_interfaces_[kEff].set_value(c.tau_ff);
  (void)command_interfaces_[kKp].set_value(c.kp);
  (void)command_interfaces_[kKd].set_value(c.kd);
}

CallbackReturn GripperFreedriveController::on_activate(const rclcpp_lifecycle::State &)
{
  auto log = get_node()->get_logger();
  if (command_interfaces_.size() != kNumCmd || state_interfaces_.size() != kNumState) {
    RCLCPP_ERROR(log, "interfaces missing (does the hardware export kp/kd for the gripper?)");
    return CallbackReturn::ERROR;
  }
  const auto kp = command_interfaces_[kKp].get_optional<double>();
  const auto kd = command_interfaces_[kKd].get_optional<double>();
  if (!kp || !kd || !std::isfinite(*kp) || !std::isfinite(*kd) || *kp <= 0.0) {
    RCLCPP_ERROR(log, "hardware reports no gripper gains on kp/kd");
    return CallbackReturn::ERROR;
  }
  if (!read_state(phi_, dphi_, tau_)) {
    RCLCPP_ERROR(log, "%s sends no feedback: refusing to activate", joint_.c_str());
    return CallbackReturn::ERROR;
  }
  kp_pos_ = *kp;
  kd_pos_ = *kd;
  core_.start(phi_, dphi_, tau_, upper_ * rad_per_m_);
  RCLCPP_INFO(log, "active at %.1f mm with %.2f N.m closing torque: %s, kp %.1f, kd %.2f",
    1000.0 * phi_ / rad_per_m_, tau_, gripper_phase_name(core_.phase()), core_.grip_kp(),
    core_.grip_kd());
  // Until the first update keep the torque the motor applies now.
  GripperCommand c;
  c.kd = kd_pos_;
  c.phi_des = phi_;
  c.kp = core_.phase() == GripperPhase::kGrip ? 0.0 : kp_pos_;
  c.tau_ff = core_.phase() == GripperPhase::kGrip ? std::min(tau_, core_.params().grip_torque_max) : 0.0;
  write(c);
  return CallbackReturn::SUCCESS;
}

CallbackReturn GripperFreedriveController::on_deactivate(const rclcpp_lifecycle::State &)
{
  if (command_interfaces_.size() == kNumCmd && kp_pos_ > 0.0) {
    (void)read_state(phi_, dphi_, tau_);
    GripperCommand c;
    c.kp = kp_pos_;
    c.kd = kd_pos_;
    c.phi_des = position_command() * rad_per_m_;
    write(c);
  }
  return CallbackReturn::SUCCESS;
}

controller_interface::return_type GripperFreedriveController::update(
  const rclcpp::Time & time, const rclcpp::Duration & period)
{
  if (dirty_) {
    std::unique_lock<std::mutex> lock(params_mutex_, std::try_to_lock);
    if (lock.owns_lock()) {
      core_.params() = pending_;
      dirty_ = false;
    }
  }
  if (!read_state(phi_, dphi_, tau_)) {
    return controller_interface::return_type::OK;     // keep the last command
  }
  GripperCommand c;
  core_.update(period.seconds(), phi_, dphi_, c);
  write(c);

  if (state_publish_rate_ > 0.0 &&
    (time.nanoseconds() - last_publish_ns_) * 1e-9 >= 1.0 / state_publish_rate_)
  {
    last_publish_ns_ = time.nanoseconds();
    std_msgs::msg::String msg;
    char buf[96];
    if (core_.phase() == GripperPhase::kGrip) {
      std::snprintf(buf, sizeof(buf), "GRIP %.2f N.m cmd=%.4f", core_.grip_torque(),
        position_command());
    } else {
      std::snprintf(buf, sizeof(buf), "%s", gripper_phase_name(core_.phase()));
    }
    msg.data = buf;
    (void)rt_state_pub_->try_publish(msg);
  }
  return controller_interface::return_type::OK;
}

}  // namespace walkie_freedrive

PLUGINLIB_EXPORT_CLASS(
  walkie_freedrive::GripperFreedriveController, controller_interface::ControllerInterface)
