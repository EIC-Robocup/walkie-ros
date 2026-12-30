// Copyright 2026 EIC RoboCup 2026
// Licensed under the Apache License, Version 2.0

// MocapPosePlugin: moves mocap bodies to the poses received on ROS topics.
//
// Parameters (in the plugin's entry under mujoco_plugins, e.g. mujoco_plugins.mocap_pose.):
//   body_names    string[]  mocap bodies to drive (default: [])
//   topic_prefix  string    each body listens on <topic_prefix>/<body>/pose
//                           (geometry_msgs/PoseStamped in the MuJoCo world frame, which is
//                           the map frame of the named worlds; default: /mujoco/mocap)
// A body missing from the model, or not mocap, is skipped with a log line, so the entry can
// stay in the shared plugin config while only some worlds have the body.

#include <mujoco/mujoco.h>

#include <array>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "geometry_msgs/msg/pose_stamped.hpp"
#include "mujoco_ros2_control_plugins/mujoco_ros2_control_plugins_base.hpp"
#include "pluginlib/class_list_macros.hpp"
#include "rclcpp/rclcpp.hpp"

namespace walkie_mujoco_plugins
{

class MocapPosePlugin : public mujoco_ros2_control_plugins::MuJoCoROS2ControlPluginBase
{
public:
  bool init(rclcpp::Node::SharedPtr node, const mjModel * model, mjData * /*data*/) override
  {
    // mujoco_ros2_control hands each plugin a sub-node named after its entry; the
    // parameters stay on the main node as mujoco_plugins.<entry>.<name>.
    const std::string prefix = "mujoco_plugins." + node->get_sub_namespace() + ".";
    const auto names = param<std::vector<std::string>>(
      node, prefix + "body_names", std::vector<std::string>{});
    const auto topic_prefix = param<std::string>(node, prefix + "topic_prefix", "/mujoco/mocap");
    if (names.empty()) {
      RCLCPP_WARN(node->get_logger(), "MocapPosePlugin: body_names is empty, nothing to move.");
    }

    for (const auto & name : names) {
      const int body = mj_name2id(model, mjOBJ_BODY, name.c_str());
      if (body < 0 || model->body_mocapid[body] < 0) {
        RCLCPP_INFO(node->get_logger(), "MocapPosePlugin: no mocap body '%s' in this model, "
          "skipped.", name.c_str());
        continue;
      }
      auto target = std::make_unique<Target>();
      target->mocap = model->body_mocapid[body];
      Target * t = target.get();
      const std::string topic = topic_prefix + "/" + name + "/pose";
      target->sub = node->create_subscription<geometry_msgs::msg::PoseStamped>(
        topic, rclcpp::QoS(10),
        [this, t](const geometry_msgs::msg::PoseStamped & msg) {
          std::lock_guard<std::mutex> lock(mutex_);
          const auto & p = msg.pose.position;
          const auto & q = msg.pose.orientation;
          t->pos = {p.x, p.y, p.z};
          // MuJoCo quaternions are (w, x, y, z); an all-zero ROS quaternion means identity.
          const bool zero = q.x == 0.0 && q.y == 0.0 && q.z == 0.0 && q.w == 0.0;
          t->quat = zero ? std::array<double, 4>{1.0, 0.0, 0.0, 0.0} :
          std::array<double, 4>{q.w, q.x, q.y, q.z};
          t->fresh = true;
        });
      RCLCPP_INFO(node->get_logger(), "MocapPosePlugin: body '%s' follows %s", name.c_str(),
        topic.c_str());
      targets_.push_back(std::move(target));
    }
    return true;
  }

  // Physics thread, before every step: copy the latest pose into the live data.
  void pre_step(mjData * data) override
  {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto & t : targets_) {
      if (!t->fresh) {continue;}
      for (int i = 0; i < 3; ++i) {data->mocap_pos[3 * t->mocap + i] = t->pos[i];}
      for (int i = 0; i < 4; ++i) {data->mocap_quat[4 * t->mocap + i] = t->quat[i];}
    }
  }

  void cleanup() override
  {
    std::lock_guard<std::mutex> lock(mutex_);
    targets_.clear();
  }

private:
  struct Target
  {
    int mocap{-1};
    std::array<double, 3> pos{};
    std::array<double, 4> quat{1.0, 0.0, 0.0, 0.0};
    bool fresh{false};
    rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr sub;
  };

  template<typename T>
  static T param(const rclcpp::Node::SharedPtr & node, const std::string & name, const T & dflt)
  {
    if (!node->has_parameter(name)) {
      node->declare_parameter<T>(name, dflt);
    }
    return node->get_parameter(name).get_value<T>();
  }

  std::mutex mutex_;
  std::vector<std::unique_ptr<Target>> targets_;
};

}  // namespace walkie_mujoco_plugins

PLUGINLIB_EXPORT_CLASS(
  walkie_mujoco_plugins::MocapPosePlugin,
  mujoco_ros2_control_plugins::MuJoCoROS2ControlPluginBase)
