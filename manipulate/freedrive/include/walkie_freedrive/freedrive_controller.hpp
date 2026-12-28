// ros2_control controller that runs FreedriveCore on one OpenArm.
//
// Claims, per joint: position, velocity, effort, kp, kd command interfaces (OpenArm_v10HW) and
// position, velocity state interfaces. On activation it holds the current pose with the gains the
// hardware reports on kp/kd (control_gains.yaml); ~/enable (std_srvs/SetBool) crossfades into
// freedrive and back. ~/heartbeat (std_msgs/Empty) must arrive within heartbeat_timeout while
// freedrive is on, otherwise the controller turns freedrive off and holds. ~/state
// (std_msgs/String) publishes the phase: POSITION, RAMP_IN, FREE, HOLD, RAMP_OUT.
#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "kdl/chain.hpp"
#include "kdl/chainjnttojacsolver.hpp"
#include "kdl/jacobian.hpp"
#include "kdl/jntarray.hpp"
#include "controller_interface/controller_interface.hpp"
#include "rclcpp/rclcpp.hpp"
#include "realtime_tools/realtime_publisher.hpp"
#include "std_msgs/msg/empty.hpp"
#include "std_msgs/msg/string.hpp"
#include "std_srvs/srv/set_bool.hpp"
#include "walkie_freedrive/freedrive_core.hpp"

namespace walkie_freedrive
{

class FreedriveController : public controller_interface::ControllerInterface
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
  enum CmdIdx { kPos = 0, kVel, kEff, kKp, kKd, kNumCmd };
  enum StateIdx { kStPos = 0, kStVel, kNumState };

  bool read_params(Params & out, std::string & error);
  bool read_state(std::vector<double> & q, std::vector<double> & dq);
  void hold_and_restore();
  bool setup_payload(const std::string & link, const std::vector<double> & xyz);
  void update_payload(double dt);
  rcl_interfaces::msg::SetParametersResult on_params(const std::vector<rclcpp::Parameter> & ps);

  std::vector<std::string> joints_;
  std::vector<int> joint_numbers_;
  std::vector<double> lower_, upper_, kp_pos_, kd_pos_;
  std::vector<double> q_, dq_;
  FreedriveCore core_;
  Command cmd_;

  // Object in the hand: payload_mass_ kg at the tip of payload_chain_ (root link -> payload_link + xyz).
  KDL::Chain payload_chain_;
  std::unique_ptr<KDL::ChainJntToJacSolver> payload_solver_;  // null: no payload_link in the URDF
  KDL::JntArray payload_q_;
  KDL::Jacobian payload_jac_;
  std::vector<int> payload_index_;            // chain joint of each arm joint, -1 if not in the chain
  std::vector<double> payload_tau_;
  std::atomic<double> payload_mass_{0.0};     // kg, target
  double payload_now_ = 0.0;                  // kg, follows the target at kPayloadRate
  double payload_max_ = 2.0;
  double heartbeat_timeout_ = 1.0;
  bool reject_silent_motors_ = true;
  double state_publish_rate_ = 10.0;

  std::atomic<int> enable_request_{-1};       // -1 none, 0 off, 1 on
  std::atomic<int64_t> last_heartbeat_ns_{0};
  std::atomic<bool> active_{false};
  std::atomic<bool> silent_{false};
  std::mutex params_mutex_;
  Params pending_params_;
  std::atomic<bool> params_dirty_{false};
  int64_t last_publish_ns_ = 0;

  rclcpp::Service<std_srvs::srv::SetBool>::SharedPtr enable_srv_;
  rclcpp::Subscription<std_msgs::msg::Empty>::SharedPtr heartbeat_sub_;
  std::shared_ptr<rclcpp::Publisher<std_msgs::msg::String>> state_pub_;
  std::unique_ptr<realtime_tools::RealtimePublisher<std_msgs::msg::String>> rt_state_pub_;
  rclcpp::node_interfaces::OnSetParametersCallbackHandle::SharedPtr params_cb_;
};

}  // namespace walkie_freedrive
