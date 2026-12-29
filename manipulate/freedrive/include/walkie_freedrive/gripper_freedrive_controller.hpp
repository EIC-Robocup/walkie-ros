// ros2_control controller that runs GripperCore on one OpenArm gripper.
//
// Works from activation to deactivation, without enable or heartbeat: if the script or the arm's
// freedrive stops, an object stays gripped. ~/state (std_msgs/String): "MOVE", "PROBE" or
// "GRIP <squeeze> N.m cmd=<finger position that gives this squeeze in position mode>".
#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "controller_interface/controller_interface.hpp"
#include "rclcpp/rclcpp.hpp"
#include "realtime_tools/realtime_publisher.hpp"
#include "std_msgs/msg/string.hpp"
#include "walkie_freedrive/gripper_core.hpp"

namespace walkie_freedrive
{

class GripperFreedriveController : public controller_interface::ControllerInterface
{
public:
  controller_interface::CallbackReturn on_init() override;
  controller_interface::InterfaceConfiguration command_interface_configuration() const override;
  controller_interface::InterfaceConfiguration state_interface_configuration() const override;
  controller_interface::CallbackReturn on_configure(const rclcpp_lifecycle::State &) override;
  controller_interface::CallbackReturn on_activate(const rclcpp_lifecycle::State &) override;
  controller_interface::CallbackReturn on_deactivate(const rclcpp_lifecycle::State &) override;
  controller_interface::return_type update(
    const rclcpp::Time & time, const rclcpp::Duration & period) override;

private:
  enum CmdIdx { kPos = 0, kEff, kKp, kKd, kNumCmd };
  enum StateIdx { kStPos = 0, kStVel, kStEff, kNumState };
  bool read_state(double & phi, double & dphi, double & tau);
  void write(const GripperCommand & c);
  double position_command() const;    // finger position [m] that squeezes the same in position mode

  std::string joint_;
  double rad_per_m_ = 23.8;           // motor rad per m of finger travel (OpenArm_v10HW)
  double upper_ = 0.044;
  double state_publish_rate_ = 10.0;
  double kp_pos_ = 0.0, kd_pos_ = 0.0;
  double phi_ = 0.0, dphi_ = 0.0, tau_ = 0.0;
  GripperCore core_;
  std::mutex params_mutex_;
  GripperParams pending_;
  std::atomic<bool> dirty_{false};
  int64_t last_publish_ns_ = 0;
  std::shared_ptr<rclcpp::Publisher<std_msgs::msg::String>> state_pub_;
  std::unique_ptr<realtime_tools::RealtimePublisher<std_msgs::msg::String>> rt_state_pub_;
  rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr params_cb_;
};

}  // namespace walkie_freedrive
