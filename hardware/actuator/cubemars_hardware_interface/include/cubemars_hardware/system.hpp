// credit: https://github.com/ros-controls/ros2_control_demos
#ifndef CUBEMARS_HARDWARE__SYSTEM_HPP_
#define CUBEMARS_HARDWARE__SYSTEM_HPP_

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "hardware_interface/handle.hpp"
#include "hardware_interface/hardware_info.hpp"
#include "hardware_interface/system_interface.hpp"
#include "hardware_interface/types/hardware_component_interface_params.hpp"
#include "hardware_interface/types/hardware_interface_return_values.hpp"
#include "rclcpp/macros.hpp"
#include "rclcpp/service.hpp"
#include "rclcpp_lifecycle/node_interfaces/lifecycle_node_interface.hpp"
#include "rclcpp_lifecycle/state.hpp"
#include "std_srvs/srv/trigger.hpp"

#include "cubemars_hardware/can.hpp"
#include "cubemars_hardware/homing_state_machine.hpp"
#include "cubemars_hardware/position_estimator.hpp"
#include "cubemars_hardware/visibility_control.h"

namespace cubemars_hardware
{
class CubeMarsSystemHardware : public hardware_interface::SystemInterface
{
public:
  RCLCPP_SHARED_PTR_DEFINITIONS(CubeMarsSystemHardware);

  virtual ~CubeMarsSystemHardware();

  CUBEMARS_HARDWARE_PUBLIC
  hardware_interface::CallbackReturn on_init(
    const hardware_interface::HardwareComponentInterfaceParams & params) override;

  CUBEMARS_HARDWARE_PUBLIC
  hardware_interface::CallbackReturn on_configure(
    const rclcpp_lifecycle::State & previous_state) override;

  CUBEMARS_HARDWARE_PUBLIC
  hardware_interface::CallbackReturn on_cleanup(
    const rclcpp_lifecycle::State & previous_state) override;

  CUBEMARS_HARDWARE_PUBLIC
  std::vector<hardware_interface::StateInterface> export_state_interfaces() override;

  CUBEMARS_HARDWARE_PUBLIC
  std::vector<hardware_interface::CommandInterface> export_command_interfaces() override;

  CUBEMARS_HARDWARE_PUBLIC
  hardware_interface::return_type prepare_command_mode_switch(
    const std::vector<std::string> & start_interfaces,
    const std::vector<std::string> & stop_interfaces) override;

  CUBEMARS_HARDWARE_PUBLIC
  hardware_interface::return_type perform_command_mode_switch(
    const std::vector<std::string> & start_interfaces,
    const std::vector<std::string> & stop_interfaces) override;

  CUBEMARS_HARDWARE_PUBLIC
  hardware_interface::CallbackReturn on_activate(
    const rclcpp_lifecycle::State & previous_state) override;

  CUBEMARS_HARDWARE_PUBLIC
  hardware_interface::CallbackReturn on_deactivate(
    const rclcpp_lifecycle::State & previous_state) override;

  CUBEMARS_HARDWARE_PUBLIC
  hardware_interface::return_type read(
    const rclcpp::Time & time, const rclcpp::Duration & period) override;

  CUBEMARS_HARDWARE_PUBLIC
  hardware_interface::return_type write(
    const rclcpp::Time & time, const rclcpp::Duration & period) override;

private:
  struct RawStatusFrame
  {
    std::int16_t pos_raw{0};
    std::int16_t vel_raw{0};
    std::int16_t curr_raw{0};
    std::int8_t temp_raw{0};
  };

  void send_zero_current(std::size_t joint_idx);
  void send_velocity_erpm(std::size_t joint_idx, double erpm);
  bool send_position_command(std::size_t joint_idx, double command_position, bool use_speed_limit);

  // Command interfaces
  std::vector<double> hw_commands_positions_;
  std::vector<double> hw_commands_velocities_;
  std::vector<double> hw_commands_accelerations_;
  std::vector<double> hw_commands_efforts_;

  // State interfaces
  std::vector<double> hw_states_positions_;
  std::vector<double> hw_states_velocities_;
  std::vector<double> hw_states_efforts_;
  std::vector<double> hw_states_temperatures_;

  // Latest raw telemetry (for homing and diagnostics)
  std::vector<double> hw_raw_currents_a_;
  std::vector<double> hw_raw_vel_erpm_;
  std::vector<bool> telemetry_received_;
  std::vector<std::vector<RawStatusFrame>> rx_frames_;

  // Motor parameters
  std::vector<double> erpm_conversions_;
  std::vector<double> torque_constants_;
  std::vector<double> internal_gear_ratios_;
  std::vector<double> external_gear_ratios_;
  std::vector<double> enc_offs_;
  std::vector<double> trq_limits_;
  std::vector<double> max_current_limits_;
  std::vector<std::pair<std::int16_t, std::int16_t>> limits_;
  std::vector<bool> read_only_;

  // Prismatic (linear) joint mapping: when m_per_rad_[i] != 0.0, joint units are meters.
  std::vector<double> m_per_rad_;
  std::vector<double> origin_positions_;
  std::vector<bool> has_position_limits_;
  std::vector<double> min_positions_;
  std::vector<double> max_positions_;

  // Multi-turn / hybrid position feedback estimators (one per joint)
  std::vector<PositionEstimator> position_estimators_;

  // Non-blocking homing state machines & post-homing command hold guards
  std::vector<bool> homing_enabled_;
  std::vector<HomingStateMachine> homing_machines_;
  std::vector<bool> hold_active_;
  std::vector<double> hold_target_;
  std::vector<double> held_command_;
  bool any_homing_enabled_{false};
  std::string homing_service_name_{"/lift/home"};
  std::atomic<bool> home_requested_{false};
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr homing_service_;

  // CAN interface
  CanSocket can_;
  std::string can_itf_;
  std::vector<std::uint32_t> can_ids_;

  // Control modes (CubeMars AK servo CAN packet IDs)
  enum control_mode_t : std::uint8_t
  {
    CURRENT_LOOP = 1,
    SPEED_LOOP = 3,
    POSITION_LOOP = 4,
    SET_ORIGIN_MODE = 5,
    POSITION_SPEED_LOOP = 6,
    UNDEFINED
  };

  // Command mode switch variables
  std::vector<bool> stop_modes_;
  std::vector<control_mode_t> start_modes_;

  // Active control mode for each actuator
  std::vector<control_mode_t> control_mode_;

  // Gripper grasp detection variables
  std::vector<bool> grasp_detect_;      // Is grasp detection enabled for this joint?
  std::vector<bool> grasp_detected_;    // Has a grasp been detected?
  std::vector<double> target_position_; // Position to hold when grasp is detected
};

}  // namespace cubemars_hardware

#endif  // CUBEMARS_HARDWARE__SYSTEM_HPP_
