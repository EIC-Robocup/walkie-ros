#include "walkie_freedrive/freedrive_controller.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>

#include "kdl/frames.hpp"
#include "kdl/tree.hpp"
#include "kdl_parser/kdl_parser.hpp"
#include "pluginlib/class_list_macros.hpp"
#include "urdf/model.h"

namespace walkie_freedrive
{

using controller_interface::CallbackReturn;
using controller_interface::interface_configuration_type;
using controller_interface::InterfaceConfiguration;

namespace
{
const char * const kCmdNames[] = {"position", "velocity", "effort", "kp", "kd"};
const char * const kStateNames[] = {"position", "velocity"};
constexpr double kGravity = 9.81;
constexpr double kPayloadRate = 2.0;  // kg/s

int trailing_number(const std::string & name)
{
  std::size_t i = name.size();
  while (i > 0 && std::isdigit(static_cast<unsigned char>(name[i - 1]))) {
    --i;
  }
  return i == name.size() ? -1 : std::stoi(name.substr(i));
}
}  // namespace

CallbackReturn FreedriveController::on_init()
{
  const Params d;
  auto_declare<std::vector<std::string>>("joints", {});
  auto_declare<double>("heartbeat_timeout", 1.0);
  auto_declare<bool>("reject_silent_motors", true);
  auto_declare<double>("state_publish_rate", 10.0);
  auto_declare<double>("payload_mass", 0.0);
  auto_declare<double>("payload_max", 2.0);
  auto_declare<std::string>("payload_link", "");
  auto_declare<std::vector<double>>("payload_xyz", {0.0, 0.0, 0.0});
  auto_declare<bool>("hold_enabled", d.hold_enabled);
  for (const auto & name : Params::scalar_names()) {
    if (name != "hold_enabled") {
      auto_declare<double>(name, d.get(name));
    }
  }
  for (const auto & name : Params::array_names()) {
    const auto * a = d.get_array(name);
    auto_declare<std::vector<double>>(name, std::vector<double>(a->begin(), a->end()));
  }
  return CallbackReturn::SUCCESS;
}

InterfaceConfiguration FreedriveController::command_interface_configuration() const
{
  InterfaceConfiguration c{interface_configuration_type::INDIVIDUAL, {}};
  for (const auto & j : joints_) {
    for (const char * n : kCmdNames) {
      c.names.push_back(j + "/" + n);
    }
  }
  return c;
}

InterfaceConfiguration FreedriveController::state_interface_configuration() const
{
  InterfaceConfiguration c{interface_configuration_type::INDIVIDUAL, {}};
  for (const auto & j : joints_) {
    for (const char * n : kStateNames) {
      c.names.push_back(j + "/" + n);
    }
  }
  return c;
}

bool FreedriveController::read_params(Params & out, std::string & error)
{
  auto node = get_node();
  out.hold_enabled = node->get_parameter("hold_enabled").as_bool();
  for (const auto & name : Params::scalar_names()) {
    if (name == "hold_enabled") {
      continue;
    }
    if (!out.set(name, node->get_parameter(name).as_double())) {
      error = name + " must be a finite value >= 0";
      return false;
    }
  }
  for (const auto & name : Params::array_names()) {
    const auto v = node->get_parameter(name).as_double_array();
    if (!out.set_array(name, v.data(), v.size())) {
      error = name + " must have 7 finite values >= 0 (joint 1..7)";
      return false;
    }
  }
  return true;
}

rcl_interfaces::msg::SetParametersResult FreedriveController::on_params(
  const std::vector<rclcpp::Parameter> & ps)
{
  rcl_interfaces::msg::SetParametersResult r;
  r.successful = true;
  std::lock_guard<std::mutex> lock(params_mutex_);
  Params p = pending_params_;
  double payload = payload_mass_;
  for (const auto & prm : ps) {
    const auto & name = prm.get_name();
    bool ok = true;
    if (name == "hold_enabled") {
      p.hold_enabled = prm.as_bool();
    } else if (prm.get_type() == rclcpp::ParameterType::PARAMETER_DOUBLE &&
      p.get_array(name) == nullptr)
    {
      bool known = false;
      for (const auto & n : Params::scalar_names()) {
        known = known || n == name;
      }
      if (known) {
        ok = p.set(name, prm.as_double());
      } else if (name == "heartbeat_timeout") {
        heartbeat_timeout_ = prm.as_double();
      } else if (name == "payload_mass") {
        payload = prm.as_double();
        ok = std::isfinite(payload) && payload >= 0.0 && payload <= payload_max_ &&
          (payload == 0.0 || payload_solver_);
      }
    } else if (prm.get_type() == rclcpp::ParameterType::PARAMETER_DOUBLE_ARRAY) {
      const auto v = prm.as_double_array();
      ok = p.set_array(name, v.data(), v.size());
    }
    if (!ok) {
      r.successful = false;
      r.reason = "invalid value for " + name;
      return r;
    }
  }
  pending_params_ = p;
  params_dirty_ = true;
  payload_mass_ = payload;
  return r;
}

CallbackReturn FreedriveController::on_configure(const rclcpp_lifecycle::State &)
{
  auto node = get_node();
  joints_ = node->get_parameter("joints").as_string_array();
  if (joints_.empty()) {
    RCLCPP_ERROR(node->get_logger(), "parameter 'joints' is empty");
    return CallbackReturn::ERROR;
  }
  heartbeat_timeout_ = node->get_parameter("heartbeat_timeout").as_double();
  reject_silent_motors_ = node->get_parameter("reject_silent_motors").as_bool();
  state_publish_rate_ = node->get_parameter("state_publish_rate").as_double();

  Params p;
  std::string error;
  if (!read_params(p, error)) {
    RCLCPP_ERROR(node->get_logger(), "%s", error.c_str());
    return CallbackReturn::ERROR;
  }

  urdf::Model model;
  if (get_robot_description().empty() || !model.initString(get_robot_description())) {
    RCLCPP_ERROR(node->get_logger(), "no usable robot_description (needed for the joint limits)");
    return CallbackReturn::ERROR;
  }
  joint_numbers_.clear();
  lower_.clear();
  upper_.clear();
  for (const auto & j : joints_) {
    const int number = trailing_number(j);
    if (number < 1 || number > kArmJoints) {
      RCLCPP_ERROR(node->get_logger(), "joint '%s' does not end in its number 1..7", j.c_str());
      return CallbackReturn::ERROR;
    }
    auto uj = model.getJoint(j);
    if (!uj || !uj->limits) {
      RCLCPP_ERROR(node->get_logger(), "joint '%s' has no limits in the URDF", j.c_str());
      return CallbackReturn::ERROR;
    }
    joint_numbers_.push_back(number);
    lower_.push_back(uj->limits->lower);
    upper_.push_back(uj->limits->upper);
  }
  {
    std::lock_guard<std::mutex> lock(params_mutex_);
    pending_params_ = p;
  }
  core_.params() = p;
  q_.assign(joints_.size(), 0.0);
  dq_.assign(joints_.size(), 0.0);

  payload_max_ = node->get_parameter("payload_max").as_double();
  const auto payload_link = node->get_parameter("payload_link").as_string();
  if (!setup_payload(payload_link, node->get_parameter("payload_xyz").as_double_array()) &&
    !payload_link.empty())
  {
    RCLCPP_WARN(node->get_logger(), "payload_link '%s' or payload_xyz not usable: the weight of a "
      "held object is not compensated", payload_link.c_str());
  }
  const double mass = node->get_parameter("payload_mass").as_double();
  payload_mass_ = payload_solver_ && mass > 0.0 && mass <= payload_max_ ? mass : 0.0;

  enable_srv_ = node->create_service<std_srvs::srv::SetBool>(
    "~/enable",
    [this](const std::shared_ptr<std_srvs::srv::SetBool::Request> req,
    std::shared_ptr<std_srvs::srv::SetBool::Response> res) {
      if (!active_) {
        res->success = false;
        res->message = "controller is not active";
        return;
      }
      if (req->data && silent_) {
        res->success = false;
        res->message = "a motor sends no feedback (joint position exactly 0.0)";
        return;
      }
      last_heartbeat_ns_ = get_node()->now().nanoseconds();
      enable_request_ = req->data ? 1 : 0;
      res->success = true;
      res->message = req->data ? "freedrive on" : "freedrive off, holding";
    });
  heartbeat_sub_ = node->create_subscription<std_msgs::msg::Empty>(
    "~/heartbeat", rclcpp::SystemDefaultsQoS(),
    [this](const std_msgs::msg::Empty::SharedPtr) {
      last_heartbeat_ns_ = get_node()->now().nanoseconds();
    });
  state_pub_ = node->create_publisher<std_msgs::msg::String>("~/state", rclcpp::SystemDefaultsQoS());
  rt_state_pub_ = std::make_unique<realtime_tools::RealtimePublisher<std_msgs::msg::String>>(
    state_pub_);
  params_cb_ = node->add_on_set_parameters_callback(
    [this](const std::vector<rclcpp::Parameter> & ps) {return on_params(ps);});
  return CallbackReturn::SUCCESS;
}

bool FreedriveController::setup_payload(
  const std::string & link, const std::vector<double> & xyz)
{
  payload_solver_.reset();
  payload_tau_.assign(joints_.size(), 0.0);
  payload_index_.assign(joints_.size(), -1);
  KDL::Tree tree;
  if (link.empty() || xyz.size() != 3 ||
    !kdl_parser::treeFromString(get_robot_description(), tree) ||
    !tree.getChain(tree.getRootSegment()->first, link, payload_chain_))
  {
    return false;
  }
  payload_chain_.addSegment(KDL::Segment("payload", KDL::Joint(KDL::Joint::None),
    KDL::Frame(KDL::Vector(xyz[0], xyz[1], xyz[2]))));
  int index = 0;
  for (const auto & segment : payload_chain_.segments) {
    if (segment.getJoint().getType() == KDL::Joint::None) {
      continue;
    }
    for (std::size_t i = 0; i < joints_.size(); ++i) {
      if (joints_[i] == segment.getJoint().getName()) {
        payload_index_[i] = index;
      }
    }
    ++index;
  }
  payload_q_ = KDL::JntArray(payload_chain_.getNrOfJoints());   // others (lift) stay 0
  payload_jac_ = KDL::Jacobian(payload_chain_.getNrOfJoints());
  payload_solver_ = std::make_unique<KDL::ChainJntToJacSolver>(payload_chain_);
  return true;
}

void FreedriveController::update_payload(double dt)
{
  const double step = kPayloadRate * std::max(dt, 0.0);
  payload_now_ += std::clamp(payload_mass_ - payload_now_, -step, step);
  std::fill(payload_tau_.begin(), payload_tau_.end(), 0.0);
  if (!payload_solver_ || payload_now_ <= 0.0) {
    return;
  }
  for (std::size_t i = 0; i < joints_.size(); ++i) {
    if (payload_index_[i] >= 0) {
      payload_q_(payload_index_[i]) = q_[i];
    }
  }
  if (payload_solver_->JntToJac(payload_q_, payload_jac_) < 0) {
    return;
  }
  for (std::size_t i = 0; i < joints_.size(); ++i) {
    if (payload_index_[i] >= 0) {   // torque that carries the mass: m g dz/dq
      payload_tau_[i] = payload_now_ * kGravity * payload_jac_(2, payload_index_[i]);
    }
  }
}

bool FreedriveController::read_state(std::vector<double> & q, std::vector<double> & dq)
{
  for (std::size_t i = 0; i < joints_.size(); ++i) {
    const auto pq = state_interfaces_[i * kNumState + kStPos].get_optional<double>();
    const auto pv = state_interfaces_[i * kNumState + kStVel].get_optional<double>();
    if (!pq || !pv || !std::isfinite(*pq) || !std::isfinite(*pv)) {
      return false;
    }
    q[i] = *pq;
    dq[i] = *pv;
  }
  return true;
}

CallbackReturn FreedriveController::on_activate(const rclcpp_lifecycle::State &)
{
  auto log = get_node()->get_logger();
  const std::size_t n = joints_.size();
  if (command_interfaces_.size() != n * kNumCmd || state_interfaces_.size() != n * kNumState) {
    RCLCPP_ERROR(log, "interfaces missing (does the hardware export kp/kd?)");
    return CallbackReturn::ERROR;
  }
  kp_pos_.assign(n, 0.0);
  kd_pos_.assign(n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    const auto kp = command_interfaces_[i * kNumCmd + kKp].get_optional<double>();
    const auto kd = command_interfaces_[i * kNumCmd + kKd].get_optional<double>();
    if (!kp || !kd || !std::isfinite(*kp) || !std::isfinite(*kd) || *kp <= 0.0) {
      RCLCPP_ERROR(log, "%s: hardware reports no position gains on kp/kd", joints_[i].c_str());
      return CallbackReturn::ERROR;
    }
    kp_pos_[i] = *kp;
    kd_pos_[i] = *kd;
  }
  if (!read_state(q_, dq_)) {
    RCLCPP_ERROR(log, "joint state not available");
    return CallbackReturn::ERROR;
  }
  if (reject_silent_motors_) {
    for (std::size_t i = 0; i < n; ++i) {
      if (q_[i] == 0.0) {
        RCLCPP_ERROR(log, "%s sends no feedback (position exactly 0.0): refusing to activate",
          joints_[i].c_str());
        return CallbackReturn::ERROR;
      }
    }
  }
  core_.configure(joint_numbers_, kp_pos_, kd_pos_, lower_, upper_);
  core_.start(q_.data());
  enable_request_ = -1;
  payload_now_ = payload_mass_;   // fades in with the freedrive ramp
  silent_ = false;
  for (std::size_t i = 0; i < n; ++i) {
    auto & c = command_interfaces_;
    (void)c[i * kNumCmd + kPos].set_value(q_[i]);
    (void)c[i * kNumCmd + kVel].set_value(0.0);
    (void)c[i * kNumCmd + kEff].set_value(0.0);
  }
  active_ = true;
  RCLCPP_INFO(log, "active, holding the current pose; call ~/enable to start freedrive");
  return CallbackReturn::SUCCESS;
}

void FreedriveController::hold_and_restore()
{
  for (std::size_t i = 0; i < joints_.size(); ++i) {
    auto & c = command_interfaces_;
    if (c.size() < (i + 1) * kNumCmd) {
      return;
    }
    // the next controller (joint_trajectory_controller) starts from these values
    (void)c[i * kNumCmd + kPos].set_value(q_[i]);
    (void)c[i * kNumCmd + kVel].set_value(0.0);
    (void)c[i * kNumCmd + kEff].set_value(0.0);
    (void)c[i * kNumCmd + kKp].set_value(kp_pos_[i]);
    (void)c[i * kNumCmd + kKd].set_value(kd_pos_[i]);
  }
}

CallbackReturn FreedriveController::on_deactivate(const rclcpp_lifecycle::State &)
{
  active_ = false;
  if (read_state(q_, dq_)) {
    hold_and_restore();
  }
  if (core_.phase() != Phase::kPosition) {
    RCLCPP_WARN(get_node()->get_logger(),
      "deactivated during %s: gains jump back to position mode", phase_name(core_.phase()));
  }
  return CallbackReturn::SUCCESS;
}

controller_interface::return_type FreedriveController::update(
  const rclcpp::Time & time, const rclcpp::Duration & period)
{
  auto log = get_node()->get_logger();
  if (params_dirty_) {
    std::unique_lock<std::mutex> lock(params_mutex_, std::try_to_lock);
    if (lock.owns_lock()) {
      core_.params() = pending_params_;
      params_dirty_ = false;
    }
  }
  if (!read_state(q_, dq_)) {
    core_.set_enabled(false);  // keep the last command; hold
    return controller_interface::return_type::OK;
  }
  if (reject_silent_motors_) {
    bool silent = false;
    for (double v : q_) {
      silent = silent || v == 0.0;
    }
    silent_ = silent;
    if (silent && core_.enabled()) {
      RCLCPP_ERROR(log, "a motor stopped sending feedback: freedrive off");
      core_.set_enabled(false);
    }
  }
  const int req = enable_request_.exchange(-1);
  if (req >= 0) {
    core_.set_enabled(req == 1);
  }
  if (core_.enabled() && heartbeat_timeout_ > 0.0 &&
    (time.nanoseconds() - last_heartbeat_ns_.load()) * 1e-9 > heartbeat_timeout_)
  {
    RCLCPP_WARN(log, "no heartbeat for %.2f s: freedrive off, holding", heartbeat_timeout_);
    core_.set_enabled(false);
  }

  update_payload(period.seconds());
  core_.update(period.seconds(), q_.data(), dq_.data(), cmd_, payload_tau_.data());
  for (std::size_t i = 0; i < joints_.size(); ++i) {
    auto & c = command_interfaces_;
    (void)c[i * kNumCmd + kPos].set_value(cmd_.q[i]);
    (void)c[i * kNumCmd + kVel].set_value(cmd_.dq[i]);
    (void)c[i * kNumCmd + kEff].set_value(cmd_.tau[i]);
    (void)c[i * kNumCmd + kKp].set_value(cmd_.kp[i]);
    (void)c[i * kNumCmd + kKd].set_value(cmd_.kd[i]);
  }

  if (state_publish_rate_ > 0.0 &&
    (time.nanoseconds() - last_publish_ns_) * 1e-9 >= 1.0 / state_publish_rate_)
  {
    last_publish_ns_ = time.nanoseconds();
    std_msgs::msg::String msg;
    char buf[96];
    std::snprintf(buf, sizeof(buf), "%s blend=%.2f holding=%d payload=%.2f",
      phase_name(core_.phase()), core_.blend(), core_.holding() ? 1 : 0, payload_now_);
    msg.data = buf;
    (void)rt_state_pub_->try_publish(msg);
  }
  return controller_interface::return_type::OK;
}

}  // namespace walkie_freedrive

PLUGINLIB_EXPORT_CLASS(walkie_freedrive::FreedriveController, controller_interface::ControllerInterface)
