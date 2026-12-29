#include "cubemars_hardware/system.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <string>
#include <unordered_set>
#include <vector>

#include "hardware_interface/types/hardware_interface_type_values.hpp"
#include "rclcpp/rclcpp.hpp"

namespace cubemars_hardware
{
namespace
{
// CubeMars servo-mode status frames use extended CAN ID 0x2900 | motor_id.
constexpr std::uint32_t kStatusFrameBase = 0x2900U;
constexpr std::uint32_t kStatusFrameMask = 0xFFFFU;
// CubeMars servo manual: status current is int16 in 0.01 A units, valid range +/-6000 (+/-60 A).
constexpr double kMaxRawCurrent = 6000.0;
constexpr double kMaxPlausibleCurrentFactor = 3.0;
constexpr double kDefaultMaxCurrentA = 60.0;
constexpr double kHoldSnapTolerance = 0.005;

double get_param_double(
  const std::unordered_map<std::string, std::string> & params,
  const std::string & key,
  double default_val)
{
  const auto it = params.find(key);
  if (it == params.end()) {
    return default_val;
  }
  return std::stod(it->second);
}

int get_param_int(
  const std::unordered_map<std::string, std::string> & params,
  const std::string & key,
  int default_val)
{
  const auto it = params.find(key);
  if (it == params.end()) {
    return default_val;
  }
  return std::stoi(it->second);
}

std::string get_param_str(
  const std::unordered_map<std::string, std::string> & params,
  const std::string & key,
  const std::string & default_val)
{
  const auto it = params.find(key);
  if (it == params.end()) {
    return default_val;
  }
  return it->second;
}

double steady_now_seconds()
{
  using Clock = std::chrono::steady_clock;
  return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}
}  // namespace

CubeMarsSystemHardware::~CubeMarsSystemHardware()
{
  // If the controller manager is shutdown via Ctrl + C
  on_cleanup(rclcpp_lifecycle::State());
}

hardware_interface::CallbackReturn CubeMarsSystemHardware::on_init(
  const hardware_interface::HardwareComponentInterfaceParams & params)
{
  if (
    hardware_interface::SystemInterface::on_init(params) !=
    hardware_interface::CallbackReturn::SUCCESS)
  {
    return hardware_interface::CallbackReturn::ERROR;
  }

  if (info_.hardware_parameters.count("can_interface") != 0) {
    can_itf_ = info_.hardware_parameters.at("can_interface");
  } else {
    RCLCPP_FATAL(
      rclcpp::get_logger("CubeMarsSystemHardware"),
      "No can_interface specified in URDF");
    return hardware_interface::CallbackReturn::ERROR;
  }

  homing_service_name_ = get_param_str(info_.hardware_parameters, "homing_service_name", "/lift/home");

  const std::size_t n = info_.joints.size();
  hw_states_positions_.assign(n, 0.0);
  hw_states_velocities_.assign(n, 0.0);
  hw_states_efforts_.assign(n, 0.0);
  hw_states_temperatures_.assign(n, 0.0);
  hw_commands_positions_.assign(n, std::numeric_limits<double>::quiet_NaN());
  hw_commands_velocities_.assign(n, std::numeric_limits<double>::quiet_NaN());
  hw_commands_accelerations_.assign(n, std::numeric_limits<double>::quiet_NaN());
  hw_commands_efforts_.assign(n, std::numeric_limits<double>::quiet_NaN());

  hw_raw_currents_a_.assign(n, 0.0);
  hw_raw_vel_erpm_.assign(n, 0.0);
  telemetry_received_.assign(n, false);
  rx_frames_.resize(n);
  for (auto & buf : rx_frames_) {
    buf.reserve(16);
  }

  control_mode_.assign(n, control_mode_t::UNDEFINED);
  internal_gear_ratios_.assign(n, 1.0);
  external_gear_ratios_.assign(n, 1.0);
  m_per_rad_.assign(n, 0.0);
  origin_positions_.assign(n, 0.0);
  has_position_limits_.assign(n, false);
  min_positions_.assign(n, 0.0);
  max_positions_.assign(n, 0.0);
  position_estimators_.resize(n);

  homing_enabled_.assign(n, false);
  homing_machines_.resize(n);
  hold_active_.assign(n, false);
  hold_target_.assign(n, std::numeric_limits<double>::quiet_NaN());
  held_command_.assign(n, std::numeric_limits<double>::quiet_NaN());
  any_homing_enabled_ = false;

  // Initialize gripper-specific variables
  grasp_detect_.assign(n, false);
  grasp_detected_.assign(n, false);
  target_position_.assign(n, std::numeric_limits<double>::quiet_NaN());

  for (std::size_t i = 0; i < n; i++) {
    const auto & joint = info_.joints[i];
    if (joint.parameters.count("can_id") == 0 ||
      joint.parameters.count("kt") == 0 ||
      joint.parameters.count("pole_pairs") == 0 ||
      joint.parameters.count("gear_ratio") == 0)
    {
      RCLCPP_FATAL(
        rclcpp::get_logger("CubeMarsSystemHardware"),
        "Missing required parameters (can_id, kt, pole_pairs, gear_ratio) in URDF for %s",
        joint.name.c_str());
      return hardware_interface::CallbackReturn::ERROR;
    }

    can_ids_.emplace_back(std::stoul(joint.parameters.at("can_id")));
    torque_constants_.emplace_back(std::stod(joint.parameters.at("kt")));
    internal_gear_ratios_[i] = std::stod(joint.parameters.at("gear_ratio"));
    const double erpm_conversion =
      static_cast<double>(std::stoi(joint.parameters.at("pole_pairs"))) *
      internal_gear_ratios_[i] * 60.0 / (2.0 * M_PI);
    erpm_conversions_.emplace_back(erpm_conversion);

    external_gear_ratios_[i] = get_param_double(joint.parameters, "external_gear_ratio", 1.0);
    m_per_rad_[i] = get_param_double(joint.parameters, "m_per_rad", 0.0);
    origin_positions_[i] = get_param_double(joint.parameters, "origin_position", 0.0);
    hw_states_positions_[i] = (m_per_rad_[i] != 0.0) ? origin_positions_[i] : 0.0;

    if (joint.parameters.count("min_position") != 0 &&
      joint.parameters.count("max_position") != 0)
    {
      min_positions_[i] = std::stod(joint.parameters.at("min_position"));
      max_positions_[i] = std::stod(joint.parameters.at("max_position"));
      if (min_positions_[i] >= max_positions_[i]) {
        RCLCPP_ERROR(
          rclcpp::get_logger("CubeMarsSystemHardware"),
          "Joint %s: min_position (%.4f) must be < max_position (%.4f)",
          joint.name.c_str(), min_positions_[i], max_positions_[i]);
        return hardware_interface::CallbackReturn::ERROR;
      }
      has_position_limits_[i] = true;
    }

    if (joint.parameters.count("acc_limit") != 0 &&
      joint.parameters.count("vel_limit") != 0)
    {
      double vel_rad_s = std::stod(joint.parameters.at("vel_limit"));
      double acc_rad_s2 = std::stod(joint.parameters.at("acc_limit"));
      if (m_per_rad_[i] != 0.0) {
        vel_rad_s /= std::abs(m_per_rad_[i]);
        acc_rad_s2 /= std::abs(m_per_rad_[i]);
      }
      const double vel_wire = (vel_rad_s * external_gear_ratios_[i]) * erpm_conversion / 10.0;
      const double acc_wire = (acc_rad_s2 * external_gear_ratios_[i]) * erpm_conversion / 10.0;
      if (!std::isfinite(vel_wire) || vel_wire >= 32767.0 || vel_wire <= 0.0) {
        RCLCPP_ERROR(
          rclcpp::get_logger("CubeMarsSystemHardware"),
          "Joint %s: velocity limit out of int16 wire range 1..32766 (computed %.1f)",
          joint.name.c_str(), vel_wire);
        return hardware_interface::CallbackReturn::ERROR;
      }
      if (!std::isfinite(acc_wire) || acc_wire >= 32767.0 || acc_wire <= 0.0) {
        RCLCPP_ERROR(
          rclcpp::get_logger("CubeMarsSystemHardware"),
          "Joint %s: acceleration limit out of int16 wire range 1..32766 (computed %.1f)",
          joint.name.c_str(), acc_wire);
        return hardware_interface::CallbackReturn::ERROR;
      }
      limits_.emplace_back(
        static_cast<std::int16_t>(std::llround(vel_wire)),
        static_cast<std::int16_t>(std::llround(acc_wire)));
    } else {
      limits_.emplace_back(std::make_pair(std::int16_t{0}, std::int16_t{0}));
    }

    enc_offs_.emplace_back(get_param_double(joint.parameters, "enc_off", 0.0));
    const double trq_lim = get_param_double(joint.parameters, "trq_limit", 0.0);
    trq_limits_.emplace_back(trq_lim > 0.0 ? trq_lim : 0.0);
    const double max_curr = get_param_double(joint.parameters, "max_current", kDefaultMaxCurrentA);
    max_current_limits_.emplace_back(max_curr > 0.0 ? max_curr : kDefaultMaxCurrentA);
    read_only_.emplace_back(get_param_int(joint.parameters, "read_only", 0) == 1);

    // Position feedback estimator configuration
    PositionEstimatorConfig est_cfg;
    const std::string mode_str = get_param_str(joint.parameters, "position_feedback_mode", "unwrap");
    if (!parse_position_feedback_mode(mode_str, est_cfg.mode)) {
      RCLCPP_ERROR(
        rclcpp::get_logger("CubeMarsSystemHardware"),
        "Joint %s: unknown position_feedback_mode '%s' (valid: unwrap|velocity_integrate|hybrid)",
        joint.name.c_str(), mode_str.c_str());
      return hardware_interface::CallbackReturn::ERROR;
    }
    est_cfg.saturation_threshold =
      static_cast<std::int16_t>(get_param_int(joint.parameters, "saturation_threshold", 31900));
    est_cfg.velocity_deadband_rad_s =
      get_param_double(joint.parameters, "velocity_deadband_rad_s", 0.05);
    position_estimators_[i].set_config(est_cfg);

    // Optional current-rise homing configuration
    HomingConfig home_cfg;
    home_cfg.enabled = (get_param_int(joint.parameters, "homing_enabled", 0) == 1);
    home_cfg.auto_home_on_activate =
      (get_param_int(joint.parameters, "auto_home_on_activate", 1) == 1);
    home_cfg.homing_erpm = get_param_double(joint.parameters, "homing_erpm", -8500.0);
    home_cfg.current_diff_limit_a =
      get_param_double(joint.parameters, "homing_current_diff_limit", 0.85);
    home_cfg.abs_current_cap_a =
      get_param_double(joint.parameters, "homing_abs_current_cap", 4.0);
    home_cfg.backoff_time_s =
      get_param_double(joint.parameters, "homing_backoff_time_s", 3.0);
    home_cfg.stall_vel_erpm =
      get_param_double(joint.parameters, "homing_stall_vel_erpm", 500.0);
    home_cfg.stall_timeout_s =
      get_param_double(joint.parameters, "homing_stall_timeout_s", 1.5);
    home_cfg.max_search_duration_s =
      get_param_double(joint.parameters, "homing_max_search_duration_s", 35.0);
    const std::string origin_mode_str =
      get_param_str(joint.parameters, "set_origin_mode", "temporary");
    if (!parse_set_origin_mode(origin_mode_str, home_cfg.set_origin_mode)) {
      RCLCPP_ERROR(
        rclcpp::get_logger("CubeMarsSystemHardware"),
        "Joint %s: unknown set_origin_mode '%s' (valid: temporary|permanent|restore)",
        joint.name.c_str(), origin_mode_str.c_str());
      return hardware_interface::CallbackReturn::ERROR;
    }
    homing_enabled_[i] = home_cfg.enabled;
    homing_machines_[i].set_config(home_cfg);
    if (home_cfg.enabled) {
      any_homing_enabled_ = true;
      RCLCPP_INFO(
        rclcpp::get_logger("CubeMarsSystemHardware"),
        "Homing enabled for joint %s (can_id=%u, erpm=%.0f, diff=%.2fA, cap=%.2fA, origin=%s, mode=%s)",
        joint.name.c_str(), can_ids_[i], home_cfg.homing_erpm, home_cfg.current_diff_limit_a,
        home_cfg.abs_current_cap_a, origin_mode_str.c_str(), mode_str.c_str());
    }

    // Check if this joint has grasp detection enabled (for gripper)
    if (get_param_int(joint.parameters, "grasp_detect", 0) == 1) {
      grasp_detect_[i] = true;
      RCLCPP_INFO(
        rclcpp::get_logger("CubeMarsSystemHardware"),
        "Grasp detection enabled for joint %s with torque limit %.3f Nm",
        joint.name.c_str(), trq_limits_[i]);
    }
  }

  return hardware_interface::CallbackReturn::SUCCESS;
}

hardware_interface::CallbackReturn CubeMarsSystemHardware::on_configure(
  const rclcpp_lifecycle::State & /*previous_state*/)
{
  for (std::size_t i = 0; i < info_.joints.size(); i++) {
    position_estimators_[i].reset();
    homing_machines_[i].reset();
    telemetry_received_[i] = false;
    hold_active_[i] = false;
    hold_target_[i] = std::numeric_limits<double>::quiet_NaN();
    held_command_[i] = std::numeric_limits<double>::quiet_NaN();
  }

  // Filter strictly for extended servo-mode status frames (0x2900 | can_id)
  std::vector<canid_t> filter_ids;
  filter_ids.reserve(can_ids_.size());
  for (const auto id : can_ids_) {
    filter_ids.push_back(kStatusFrameBase | (id & 0xFFU));
  }

  if (!can_.connect(can_itf_, filter_ids, kStatusFrameMask)) {
    return hardware_interface::CallbackReturn::FAILURE;
  }

  if (any_homing_enabled_ && get_node() != nullptr) {
    homing_service_ = get_node()->create_service<std_srvs::srv::Trigger>(
      homing_service_name_,
      [this](
        const std::shared_ptr<std_srvs::srv::Trigger::Request> /*req*/,
        std::shared_ptr<std_srvs::srv::Trigger::Response> res) {
        home_requested_.store(true);
        res->success = true;
        res->message = "Homing sequence requested";
        RCLCPP_INFO(
          rclcpp::get_logger("CubeMarsSystemHardware"),
          "Homing requested via service '%s'", homing_service_name_.c_str());
      });
  }

  RCLCPP_INFO(
    rclcpp::get_logger("CubeMarsSystemHardware"),
    "Communication active on %s", can_itf_.c_str());

  return hardware_interface::CallbackReturn::SUCCESS;
}

hardware_interface::CallbackReturn CubeMarsSystemHardware::on_cleanup(
  const rclcpp_lifecycle::State & /*previous_state*/)
{
  homing_service_.reset();
  const hardware_interface::CallbackReturn result = can_.disconnect()
                                                      ? hardware_interface::CallbackReturn::SUCCESS
                                                      : hardware_interface::CallbackReturn::FAILURE;

  RCLCPP_INFO(rclcpp::get_logger("CubeMarsSystemHardware"), "Communication closed");

  return result;
}

std::vector<hardware_interface::StateInterface>
CubeMarsSystemHardware::export_state_interfaces()
{
  std::vector<hardware_interface::StateInterface> state_interfaces;
  for (std::size_t i = 0; i < info_.joints.size(); i++) {
    state_interfaces.emplace_back(hardware_interface::StateInterface(
      info_.joints[i].name, hardware_interface::HW_IF_POSITION, &hw_states_positions_[i]));
    state_interfaces.emplace_back(hardware_interface::StateInterface(
      info_.joints[i].name, hardware_interface::HW_IF_VELOCITY, &hw_states_velocities_[i]));
    state_interfaces.emplace_back(hardware_interface::StateInterface(
      info_.joints[i].name, hardware_interface::HW_IF_EFFORT, &hw_states_efforts_[i]));
    state_interfaces.emplace_back(hardware_interface::StateInterface(
      info_.joints[i].name, "temperature", &hw_states_temperatures_[i]));
  }

  return state_interfaces;
}

std::vector<hardware_interface::CommandInterface>
CubeMarsSystemHardware::export_command_interfaces()
{
  std::vector<hardware_interface::CommandInterface> command_interfaces;
  for (std::size_t i = 0; i < info_.joints.size(); i++) {
    command_interfaces.emplace_back(hardware_interface::CommandInterface(
      info_.joints[i].name, hardware_interface::HW_IF_POSITION, &hw_commands_positions_[i]));
    command_interfaces.emplace_back(hardware_interface::CommandInterface(
      info_.joints[i].name, hardware_interface::HW_IF_VELOCITY, &hw_commands_velocities_[i]));
    command_interfaces.emplace_back(hardware_interface::CommandInterface(
      info_.joints[i].name, hardware_interface::HW_IF_ACCELERATION, &hw_commands_accelerations_[i]));
    command_interfaces.emplace_back(hardware_interface::CommandInterface(
      info_.joints[i].name, hardware_interface::HW_IF_EFFORT, &hw_commands_efforts_[i]));
  }

  return command_interfaces;
}

hardware_interface::return_type CubeMarsSystemHardware::prepare_command_mode_switch(
  const std::vector<std::string> & start_interfaces,
  const std::vector<std::string> & stop_interfaces)
{
  stop_modes_.clear();
  start_modes_.clear();

  stop_modes_.resize(info_.joints.size(), false);

  std::unordered_set<std::string> eff{"effort"};
  std::unordered_set<std::string> vel{"velocity"};
  std::unordered_set<std::string> pos{"position"};

  std::unordered_set<std::string> joint_interfaces;
  for (std::size_t i = 0; i < info_.joints.size(); i++) {
    for (const std::string & key : stop_interfaces) {
      RCLCPP_INFO(rclcpp::get_logger("CubeMarsSystemHardware"), "stop interface: %s", key.c_str());
      if (key.find(info_.joints[i].name) != std::string::npos) {
        stop_modes_[i] = true;
        break;
      }
    }

    joint_interfaces.clear();
    for (const std::string & key : start_interfaces) {
      RCLCPP_INFO(rclcpp::get_logger("CubeMarsSystemHardware"), "start interface: %s", key.c_str());
      if (key.find(info_.joints[i].name) != std::string::npos) {
        joint_interfaces.insert(key.substr(key.find("/") + 1));
      }
    }
    if (joint_interfaces == eff) {
      start_modes_.push_back(CURRENT_LOOP);
    } else if (joint_interfaces == vel) {
      start_modes_.push_back(SPEED_LOOP);
    } else if (joint_interfaces == pos) {
      if (limits_[i].first == 0 || limits_[i].second == 0) {
        start_modes_.push_back(POSITION_LOOP);
      } else {
        start_modes_.push_back(POSITION_SPEED_LOOP);
      }
    } else if (joint_interfaces.empty()) {
      if (stop_modes_[i]) {
        start_modes_.push_back(UNDEFINED);
      } else {
        start_modes_.push_back(control_mode_[i]);
      }
    } else {
      return hardware_interface::return_type::ERROR;
    }
  }

  return hardware_interface::return_type::OK;
}

hardware_interface::return_type CubeMarsSystemHardware::perform_command_mode_switch(
  const std::vector<std::string> & /*start_interfaces*/,
  const std::vector<std::string> & /*stop_interfaces*/)
{
  for (std::size_t i = 0; i < info_.joints.size(); i++) {
    if (stop_modes_[i]) {
      hw_commands_efforts_[i] = std::numeric_limits<double>::quiet_NaN();
      hw_commands_velocities_[i] = std::numeric_limits<double>::quiet_NaN();
      hw_commands_positions_[i] = std::numeric_limits<double>::quiet_NaN();
      grasp_detected_[i] = false;
      target_position_[i] = std::numeric_limits<double>::quiet_NaN();
    }
    control_mode_[i] = start_modes_[i];
  }
  return hardware_interface::return_type::OK;
}

hardware_interface::CallbackReturn CubeMarsSystemHardware::on_activate(
  const rclcpp_lifecycle::State & /*previous_state*/)
{
  const double now_s = steady_now_seconds();
  for (std::size_t i = 0; i < info_.joints.size(); i++) {
    position_estimators_[i].reset();
    hold_active_[i] = false;
    hold_target_[i] = std::numeric_limits<double>::quiet_NaN();
    held_command_[i] = std::numeric_limits<double>::quiet_NaN();
    if (homing_enabled_[i]) {
      if (homing_machines_[i].config().auto_home_on_activate) {
        homing_machines_[i].start(now_s);
        RCLCPP_INFO(
          rclcpp::get_logger("CubeMarsSystemHardware"),
          "Auto-starting homing sequence for joint %s", info_.joints[i].name.c_str());
      } else {
        homing_machines_[i].reset();
        RCLCPP_INFO(
          rclcpp::get_logger("CubeMarsSystemHardware"),
          "Joint %s waiting for homing service '%s'",
          info_.joints[i].name.c_str(), homing_service_name_.c_str());
      }
    }
  }
  return hardware_interface::CallbackReturn::SUCCESS;
}

hardware_interface::CallbackReturn CubeMarsSystemHardware::on_deactivate(
  const rclcpp_lifecycle::State & /*previous_state*/)
{
  for (std::size_t i = 0; i < info_.joints.size(); i++) {
    if (!read_only_[i]) {
      send_zero_current(i);
    }
    homing_machines_[i].reset();
    hold_active_[i] = false;
  }
  return hardware_interface::CallbackReturn::SUCCESS;
}

void CubeMarsSystemHardware::send_zero_current(std::size_t joint_idx)
{
  std::uint8_t data[4] = {0, 0, 0, 0};
  can_.write_message(can_ids_[joint_idx] | (CURRENT_LOOP << 8), data, 4);
}

void CubeMarsSystemHardware::send_velocity_erpm(std::size_t joint_idx, double erpm)
{
  const double clamped = std::clamp(erpm, -99999.0, 99999.0);
  const std::int32_t speed = static_cast<std::int32_t>(std::llround(clamped));
  std::uint8_t data[4];
  data[0] = static_cast<std::uint8_t>(speed >> 24);
  data[1] = static_cast<std::uint8_t>(speed >> 16);
  data[2] = static_cast<std::uint8_t>(speed >> 8);
  data[3] = static_cast<std::uint8_t>(speed);
  can_.write_message(can_ids_[joint_idx] | (SPEED_LOOP << 8), data, 4);
}

bool CubeMarsSystemHardware::send_position_command(
  std::size_t i, double command_position, bool use_speed_limit)
{
  if (has_position_limits_[i]) {
    command_position = std::clamp(command_position, min_positions_[i], max_positions_[i]);
  }

  double cmd_rad = 0.0;
  if (m_per_rad_[i] != 0.0) {
    cmd_rad =
      ((command_position - origin_positions_[i]) / m_per_rad_[i] + enc_offs_[i]) *
      external_gear_ratios_[i];
  } else {
    cmd_rad = (command_position + enc_offs_[i]) * external_gear_ratios_[i];
  }

  const std::int32_t position =
    static_cast<std::int32_t>(std::llround(cmd_rad * 10000.0 * 180.0 / M_PI));
  if (std::abs(position) >= 360000000) {
    RCLCPP_ERROR(
      rclcpp::get_logger("CubeMarsSystemHardware"),
      "Joint %s: position command exceeds maximal allowed value of 360000000: %d",
      info_.joints[i].name.c_str(), position);
    return false;
  }

  if (use_speed_limit) {
    const std::int16_t vel = limits_[i].first;
    const std::int16_t acc = limits_[i].second;
    std::uint8_t data[8];
    data[0] = static_cast<std::uint8_t>(position >> 24);
    data[1] = static_cast<std::uint8_t>(position >> 16);
    data[2] = static_cast<std::uint8_t>(position >> 8);
    data[3] = static_cast<std::uint8_t>(position);
    data[4] = static_cast<std::uint8_t>(vel >> 8);
    data[5] = static_cast<std::uint8_t>(vel);
    data[6] = static_cast<std::uint8_t>(acc >> 8);
    data[7] = static_cast<std::uint8_t>(acc);
    can_.write_message(can_ids_[i] | (POSITION_SPEED_LOOP << 8), data, 8);
  } else {
    std::uint8_t data[4];
    data[0] = static_cast<std::uint8_t>(position >> 24);
    data[1] = static_cast<std::uint8_t>(position >> 16);
    data[2] = static_cast<std::uint8_t>(position >> 8);
    data[3] = static_cast<std::uint8_t>(position);
    can_.write_message(can_ids_[i] | (POSITION_LOOP << 8), data, 4);
  }

  return true;
}

hardware_interface::return_type CubeMarsSystemHardware::read(
  const rclcpp::Time & /*time*/, const rclcpp::Duration & period)
{
  static rclcpp::Clock steady_clock(RCL_STEADY_TIME);

  for (auto & buf : rx_frames_) {
    buf.clear();
  }

  std::uint32_t read_id = 0;
  std::uint8_t read_data[8] = {0};
  std::uint8_t read_len = 0;

  // Drain all buffered CAN messages; accept only 8-byte servo status frames (0x29xx).
  while (can_.read_nonblocking(read_id, read_data, read_len)) {
    if (read_len != 8 || (read_id & 0xFF00U) != kStatusFrameBase) {
      continue;
    }

    const std::uint32_t motor_id = read_id & 0xFFU;
    auto it = std::find(can_ids_.begin(), can_ids_.end(), motor_id);
    if (it == can_ids_.end()) {
      continue;
    }

    const std::size_t i = static_cast<std::size_t>(std::distance(can_ids_.begin(), it));

    if (read_data[7] != 0) {
      switch (read_data[7]) {
        case 1:
          RCLCPP_ERROR(rclcpp::get_logger("CubeMarsSystemHardware"), "Motor %u over-temperature fault.", motor_id);
          break;
        case 2:
          RCLCPP_ERROR(rclcpp::get_logger("CubeMarsSystemHardware"), "Motor %u over-current fault.", motor_id);
          break;
        case 3:
          RCLCPP_ERROR(rclcpp::get_logger("CubeMarsSystemHardware"), "Motor %u over-voltage fault.", motor_id);
          break;
        case 4:
          RCLCPP_ERROR(rclcpp::get_logger("CubeMarsSystemHardware"), "Motor %u under-voltage fault.", motor_id);
          break;
        case 5:
          RCLCPP_ERROR(rclcpp::get_logger("CubeMarsSystemHardware"), "Motor %u encoder fault.", motor_id);
          break;
        case 6:
          RCLCPP_ERROR(rclcpp::get_logger("CubeMarsSystemHardware"), "Motor %u MOSFET over-temperature fault.", motor_id);
          break;
        case 7:
          RCLCPP_ERROR(rclcpp::get_logger("CubeMarsSystemHardware"), "Motor %u stall fault.", motor_id);
          break;
        default:
          RCLCPP_ERROR(rclcpp::get_logger("CubeMarsSystemHardware"), "Motor %u unknown fault code %u.", motor_id, read_data[7]);
          break;
      }
      send_zero_current(i);
      return hardware_interface::return_type::ERROR;
    }

    const std::int16_t raw_current =
      static_cast<std::int16_t>((static_cast<std::uint16_t>(read_data[4]) << 8) | read_data[5]);
    const double raw_current_limit = std::min(
      kMaxRawCurrent, kMaxPlausibleCurrentFactor * max_current_limits_[i] * 100.0);
    if (std::abs(static_cast<double>(raw_current)) > raw_current_limit) {
      RCLCPP_WARN(
        rclcpp::get_logger("CubeMarsSystemHardware"),
        "Dropping implausible frame for joint %s: raw_current=%d bytes=%02x %02x %02x %02x %02x %02x %02x %02x",
        info_.joints[i].name.c_str(), raw_current,
        read_data[0], read_data[1], read_data[2], read_data[3],
        read_data[4], read_data[5], read_data[6], read_data[7]);
      continue;
    }

    RawStatusFrame frame;
    frame.pos_raw =
      static_cast<std::int16_t>((static_cast<std::uint16_t>(read_data[0]) << 8) | read_data[1]);
    frame.vel_raw =
      static_cast<std::int16_t>((static_cast<std::uint16_t>(read_data[2]) << 8) | read_data[3]);
    frame.curr_raw = raw_current;
    frame.temp_raw = static_cast<std::int8_t>(read_data[6]);
    rx_frames_[i].push_back(frame);
  }

  const double period_s = period.seconds();

  for (std::size_t i = 0; i < info_.joints.size(); i++) {
    if (rx_frames_[i].empty()) {
      RCLCPP_WARN_THROTTLE(
        rclcpp::get_logger("CubeMarsSystemHardware"),
        steady_clock,
        1000,
        "No CAN status frame received from CAN ID: %u (%s)",
        can_ids_[i], info_.joints[i].name.c_str());
      continue;
    }

    // Divide this cycle's period across all frames received for joint i so
    // PositionUnwrapper sees every frame in order while velocity integration
    // never double-counts elapsed time.
    const double dt_frame = period_s / static_cast<double>(rx_frames_[i].size());
    double est_angle_rad = position_estimators_[i].angle_rad();
    double vel_out_rad_s = 0.0;
    for (const auto & frame : rx_frames_[i]) {
      vel_out_rad_s = (static_cast<double>(frame.vel_raw) * 10.0) / erpm_conversions_[i];
      est_angle_rad = position_estimators_[i].update(frame.pos_raw, vel_out_rad_s, dt_frame);
    }

    const RawStatusFrame & latest = rx_frames_[i].back();
    const double curr_a = static_cast<double>(latest.curr_raw) * 0.01;
    hw_raw_currents_a_[i] = curr_a;
    hw_raw_vel_erpm_[i] = static_cast<double>(latest.vel_raw) * 10.0;
    telemetry_received_[i] = true;

    const double joint_angle = est_angle_rad / external_gear_ratios_[i] - enc_offs_[i];
    const double joint_vel_rad_s = vel_out_rad_s / external_gear_ratios_[i];
    if (m_per_rad_[i] != 0.0) {
      hw_states_positions_[i] = origin_positions_[i] + joint_angle * m_per_rad_[i];
      hw_states_velocities_[i] = joint_vel_rad_s * m_per_rad_[i];
    } else {
      hw_states_positions_[i] = joint_angle;
      hw_states_velocities_[i] = joint_vel_rad_s;
    }
    hw_states_efforts_[i] =
      curr_a * torque_constants_[i] * internal_gear_ratios_[i] * external_gear_ratios_[i];
    hw_states_temperatures_[i] = static_cast<double>(latest.temp_raw);

    // Skip operational torque-limit shutdown while homing (homing enforces its own current cap)
    if (homing_enabled_[i] && homing_machines_[i].is_running()) {
      continue;
    }

    if (grasp_detect_[i] && trq_limits_[i] > 0.0) {
      if (std::abs(hw_states_efforts_[i]) >= trq_limits_[i]) {
        if (!grasp_detected_[i]) {
          RCLCPP_INFO(
            rclcpp::get_logger("CubeMarsSystemHardware"),
            "Grasp detected on joint %s! Torque: %.3f Nm (limit: %.3f Nm)",
            info_.joints[i].name.c_str(), hw_states_efforts_[i], trq_limits_[i]);
          grasp_detected_[i] = true;
          target_position_[i] = hw_states_positions_[i];
        }
      } else if (grasp_detected_[i] && std::abs(hw_states_efforts_[i]) < trq_limits_[i] * 0.9) {
        RCLCPP_INFO(
          rclcpp::get_logger("CubeMarsSystemHardware"),
          "Grasp released on joint %s (torque: %.3f Nm)",
          info_.joints[i].name.c_str(), hw_states_efforts_[i]);
        grasp_detected_[i] = false;
        target_position_[i] = std::numeric_limits<double>::quiet_NaN();
      }
    } else if (trq_limits_[i] > 0.0 && std::abs(hw_states_efforts_[i]) > trq_limits_[i]) {
      RCLCPP_ERROR(
        rclcpp::get_logger("CubeMarsSystemHardware"),
        "Joint %s went over torque limit (%.3f > %.3f Nm) - SAFETY SHUTDOWN!",
        info_.joints[i].name.c_str(), std::abs(hw_states_efforts_[i]), trq_limits_[i]);
      send_zero_current(i);
      return hardware_interface::return_type::ERROR;
    }

    if (read_only_[i]) {
      RCLCPP_INFO_THROTTLE(
        rclcpp::get_logger("CubeMarsSystemHardware"),
        steady_clock,
        500,
        "Joint %s: pos=%.4f vel=%.4f eff=%.3f temp=%.0fC saturated=%d",
        info_.joints[i].name.c_str(), hw_states_positions_[i], hw_states_velocities_[i],
        hw_states_efforts_[i], hw_states_temperatures_[i],
        position_estimators_[i].is_saturated() ? 1 : 0);
    }
  }

  return hardware_interface::return_type::OK;
}

hardware_interface::return_type CubeMarsSystemHardware::write(
  const rclcpp::Time & /*time*/, const rclcpp::Duration & /*period*/)
{
  static rclcpp::Clock steady_clock(RCL_STEADY_TIME);
  const double now_s = steady_now_seconds();

  if (home_requested_.exchange(false)) {
    for (std::size_t i = 0; i < info_.joints.size(); i++) {
      if (homing_enabled_[i] && !read_only_[i]) {
        homing_machines_[i].start(now_s);
        hold_active_[i] = false;
      }
    }
  }

  for (std::size_t i = 0; i < info_.joints.size(); i++) {
    if (read_only_[i]) {
      continue;
    }

    // Handle non-blocking homing state machine before handing control to ros2_control controllers.
    if (homing_enabled_[i]) {
      if (homing_machines_[i].is_running()) {
        const HomingStepOutput out = homing_machines_[i].step(
          now_s, hw_raw_currents_a_[i], hw_raw_vel_erpm_[i], telemetry_received_[i]);

        if (!out.message.empty()) {
          if (out.just_failed) {
            RCLCPP_ERROR(
              rclcpp::get_logger("CubeMarsSystemHardware"),
              "Joint %s: %s", info_.joints[i].name.c_str(), out.message.c_str());
          } else {
            RCLCPP_INFO(
              rclcpp::get_logger("CubeMarsSystemHardware"),
              "Joint %s [%s]: %s", info_.joints[i].name.c_str(),
              to_string(homing_machines_[i].phase()), out.message.c_str());
          }
        }

        switch (out.action) {
          case HomingActionType::kNone:
            break;
          case HomingActionType::kSendVelocityErpm:
            send_velocity_erpm(i, out.velocity_erpm);
            break;
          case HomingActionType::kSendZeroCurrent:
            send_zero_current(i);
            break;
          case HomingActionType::kSendSetOrigin: {
            const std::uint8_t payload[1] = {out.set_origin_mode};
            can_.write_message(can_ids_[i] | (SET_ORIGIN_MODE << 8), payload, 1);
            break;
          }
        }

        if (out.just_homed) {
          position_estimators_[i].reset(0.0, /*anchor_to_origin=*/true);
          hw_states_positions_[i] = origin_positions_[i];
          hw_states_velocities_[i] = 0.0;
          hold_active_[i] = true;
          hold_target_[i] = origin_positions_[i];
          held_command_[i] = hw_commands_positions_[i];
          const bool use_spd = (limits_[i].first != 0 && limits_[i].second != 0);
          send_position_command(i, origin_positions_[i], use_spd);
        }
        continue;
      }

      if (!homing_machines_[i].is_homed()) {
        // Unhomed or failed: keep motor disabled until homing succeeds.
        send_zero_current(i);
        continue;
      }
    }

    switch (control_mode_[i]) {
      case UNDEFINED:
      case SET_ORIGIN_MODE:
        break;

      case CURRENT_LOOP: {
        if (!std::isnan(hw_commands_efforts_[i])) {
          double command_effort = hw_commands_efforts_[i];
          if (grasp_detect_[i] && grasp_detected_[i]) {
            command_effort = 0.0;
            RCLCPP_INFO_THROTTLE(
              rclcpp::get_logger("CubeMarsSystemHardware"),
              steady_clock,
              1000,
              "Gripper joint %s holding grasp - zeroing current (commanded: %.3f Nm)",
              info_.joints[i].name.c_str(), hw_commands_efforts_[i]);
          }

          const std::int32_t current = static_cast<std::int32_t>(std::llround(
            (command_effort / (internal_gear_ratios_[i] * external_gear_ratios_[i])) *
            1000.0 / torque_constants_[i]));
          if (std::abs(current) >= 60000) {
            RCLCPP_ERROR(
              rclcpp::get_logger("CubeMarsSystemHardware"),
              "current command is over maximal allowed value of 60000: %d", current);
            return hardware_interface::return_type::ERROR;
          }

          std::uint8_t data[4];
          data[0] = static_cast<std::uint8_t>(current >> 24);
          data[1] = static_cast<std::uint8_t>(current >> 16);
          data[2] = static_cast<std::uint8_t>(current >> 8);
          data[3] = static_cast<std::uint8_t>(current);
          can_.write_message(can_ids_[i] | (CURRENT_LOOP << 8), data, 4);
        }
        break;
      }

      case SPEED_LOOP: {
        if (!std::isnan(hw_commands_velocities_[i])) {
          double command_velocity = hw_commands_velocities_[i];
          if (grasp_detect_[i] && grasp_detected_[i]) {
            command_velocity = 0.0;
            RCLCPP_INFO_THROTTLE(
              rclcpp::get_logger("CubeMarsSystemHardware"),
              steady_clock,
              1000,
              "Gripper joint %s holding grasp - zeroing velocity (commanded: %.3f)",
              info_.joints[i].name.c_str(), hw_commands_velocities_[i]);
          }
          if (m_per_rad_[i] != 0.0) {
            command_velocity /= m_per_rad_[i];
          }

          const std::int32_t speed = static_cast<std::int32_t>(std::llround(
            (command_velocity * external_gear_ratios_[i]) * erpm_conversions_[i]));
          if (std::abs(speed) >= 100000) {
            RCLCPP_ERROR(
              rclcpp::get_logger("CubeMarsSystemHardware"),
              "speed command is over maximal allowed value of 100000: %d", speed);
            return hardware_interface::return_type::ERROR;
          }

          std::uint8_t data[4];
          data[0] = static_cast<std::uint8_t>(speed >> 24);
          data[1] = static_cast<std::uint8_t>(speed >> 16);
          data[2] = static_cast<std::uint8_t>(speed >> 8);
          data[3] = static_cast<std::uint8_t>(speed);
          can_.write_message(can_ids_[i] | (SPEED_LOOP << 8), data, 4);
        }
        break;
      }

      case POSITION_LOOP:
      case POSITION_SPEED_LOOP: {
        double command_position = hw_commands_positions_[i];
        if (hold_active_[i]) {
          const HoldAction action = command_hold_action(
            command_position, held_command_[i], hold_target_[i], kHoldSnapTolerance);
          if (action == HoldAction::kRelease) {
            hold_active_[i] = false;
          } else {
            command_position = hold_target_[i];
          }
        }

        if (!std::isnan(command_position)) {
          if (grasp_detect_[i] && grasp_detected_[i]) {
            command_position = target_position_[i];
            RCLCPP_INFO_THROTTLE(
              rclcpp::get_logger("CubeMarsSystemHardware"),
              steady_clock,
              1000,
              "Gripper joint %s holding grasp: pos=%.3f (commanded=%.3f), torque=%.3f Nm",
              info_.joints[i].name.c_str(), command_position, hw_commands_positions_[i],
              hw_states_efforts_[i]);
          }

          const bool use_speed_limit = (control_mode_[i] == POSITION_SPEED_LOOP);
          if (!send_position_command(i, command_position, use_speed_limit)) {
            return hardware_interface::return_type::ERROR;
          }
        }
        break;
      }
    }
  }

  return hardware_interface::return_type::OK;
}

}  // namespace cubemars_hardware

#include "pluginlib/class_list_macros.hpp"

PLUGINLIB_EXPORT_CLASS(
  cubemars_hardware::CubeMarsSystemHardware, hardware_interface::SystemInterface)
