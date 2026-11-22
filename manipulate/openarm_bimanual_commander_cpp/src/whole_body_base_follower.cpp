// Tracks the base part of a whole-body MoveIt plan.
//
// MoveIt's base_controller entry sends a FollowJointTrajectory goal whose base
// motion is in multi_dof_trajectory, as map-frame poses and velocities. The stock
// joint_trajectory_controller ignores that field, so this node is its own server.
//
// Commands go out on /cmd_vel_smoothed, the input of Nav2's collision monitor, as
// body-frame TwistStamped messages with a fresh stamp. Nothing downstream stamps,
// rotates or ramps them.
//
// The loop is closed here, on map -> odom -> base_footprint. The omni controller runs
// open loop, so odom -> base_footprint integrates the commands, and only localization's
// map -> odom says where the base really went. AMCL moves map -> odom by a few
// centimetres at a time, and each move fed straight into the feedback term would be a
// step in the command. The commands therefore steer a pose that follows odometry tick
// by tick and takes up each correction at max_correction_speed. They then pass a ramp
// that bounds acceleration and jerk (Ruckig), which also smooths the plan's own
// acceleration steps. Stops skip the ramp. The tracking abort compares the localized
// pose with the plan at its transform's stamp, and the end check with the plan's last
// pose, on a transform from after it. The stall check uses the steered pose.
//
// An abort on one MoveIt controller does not cancel the others. Every abort here
// therefore also publishes "stop" on trajectory_execution_event, which halts the
// arm and the lift with the base.
//
// Base motion needs a live caller. The commander publishes a heartbeat that also says
// whether one of its motions is executing. Without a heartbeat this node refuses a goal
// and stops a running one, because move_group would otherwise carry on with the plan of
// a commander that has died. When the heartbeat stops during a motion that sent no base
// goal, this node still publishes one "stop" for move_group. A "stop" on
// trajectory_execution_event also ends a goal directly, which still works when
// move_group itself is what has hung.
//
// The collision monitor reports a STOP only when its state changes, so this node can
// miss one. A base that lags its trajectory and does not move under the commands is
// therefore treated as stopped. That catches commands that never reach the wheels, since
// odometry integrates only the commands the controller gets. A base that is blocked or
// slips while its controller still takes commands looks moving to odometry, and only
// localization shows the lag: the tracking abort catches that one.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <control_msgs/action/follow_joint_trajectory.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <nav2_msgs/msg/collision_monitor_state.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <rmw/rmw.h>
#include <ruckig/ruckig.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/string.hpp>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2/exceptions.h>
#include <tf2/utils.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

namespace
{
using FollowJointTrajectory = control_msgs::action::FollowJointTrajectory;
using GoalHandle = rclcpp_action::ServerGoalHandle<FollowJointTrajectory>;
using CollisionMonitorState = nav2_msgs::msg::CollisionMonitorState;

double normalizeAngle(double angle)
{
  return std::atan2(std::sin(angle), std::cos(angle));
}

struct Pose2D
{
  double x{0.0};
  double y{0.0};
  double yaw{0.0};
};

struct TrajectorySample
{
  double time{0.0};
  Pose2D pose;
  double vx{0.0};
  double vy{0.0};
  double vyaw{0.0};
};

// Linear interpolation between waypoints, shortest way round on yaw. The planner's
// samples are 0.1 s apart at base speeds of 0.12 m/s, so the error is negligible
// next to the feedback term.
TrajectorySample sampleAt(const std::vector<TrajectorySample> & samples, double time)
{
  if (time <= samples.front().time) {
    return samples.front();
  }
  if (time >= samples.back().time) {
    TrajectorySample last = samples.back();
    last.vx = last.vy = last.vyaw = 0.0;
    return last;
  }
  const auto after = std::upper_bound(
    samples.begin(), samples.end(), time,
    [](double value, const TrajectorySample & sample) {return value < sample.time;});
  const auto before = std::prev(after);
  const double span = after->time - before->time;
  const double ratio = span > 1e-9 ? (time - before->time) / span : 1.0;
  TrajectorySample out;
  out.time = time;
  out.pose.x = before->pose.x + ratio * (after->pose.x - before->pose.x);
  out.pose.y = before->pose.y + ratio * (after->pose.y - before->pose.y);
  out.pose.yaw = normalizeAngle(
    before->pose.yaw + ratio * normalizeAngle(after->pose.yaw - before->pose.yaw));
  out.vx = before->vx + ratio * (after->vx - before->vx);
  out.vy = before->vy + ratio * (after->vy - before->vy);
  out.vyaw = before->vyaw + ratio * (after->vyaw - before->vyaw);
  return out;
}

Pose2D toPose2D(const geometry_msgs::msg::Transform & transform)
{
  tf2::Quaternion rotation;
  tf2::fromMsg(transform.rotation, rotation);
  return {transform.translation.x, transform.translation.y, tf2::getYaw(rotation)};
}

// `local`, given in `frame`, expressed in the parent of `frame`.
Pose2D compose(const Pose2D & frame, const Pose2D & local)
{
  const double cos_yaw = std::cos(frame.yaw);
  const double sin_yaw = std::sin(frame.yaw);
  return {
    frame.x + cos_yaw * local.x - sin_yaw * local.y,
    frame.y + sin_yaw * local.x + cos_yaw * local.y,
    normalizeAngle(frame.yaw + local.yaw)};
}

// `to` expressed in `from`, so that compose(from, between(from, to)) is `to`.
Pose2D between(const Pose2D & from, const Pose2D & to)
{
  const double cos_yaw = std::cos(from.yaw);
  const double sin_yaw = std::sin(from.yaw);
  const double dx = to.x - from.x;
  const double dy = to.y - from.y;
  return {cos_yaw * dx + sin_yaw * dy, -sin_yaw * dx + cos_yaw * dy,
    normalizeAngle(to.yaw - from.yaw)};
}

// The error less the deadband, with no step at the band's edge.
double outsideDeadband(double error, double band)
{
  return std::copysign(std::max(0.0, std::fabs(error) - band), error);
}

// The base pose that the commands steer. Odometry carries it from tick to tick, and it
// moves toward the localized pose at a bounded speed, so that a jump in map -> odom
// reaches the feedback term as a ramp.
class SteeredPose
{
public:
  SteeredPose(double max_speed, double max_yaw_rate)
  : max_speed_(max_speed), max_yaw_rate_(max_yaw_rate) {}

  const Pose2D & update(const Pose2D & odom_to_base, const Pose2D & map_to_base, double dt)
  {
    if (!pose_) {
      pose_ = map_to_base;
    } else {
      Pose2D next = compose(*pose_, between(last_odom_to_base_, odom_to_base));
      const double dx = map_to_base.x - next.x;
      const double dy = map_to_base.y - next.y;
      const double distance = std::hypot(dx, dy);
      const double step = max_speed_ * dt;
      const double share = distance > step ? step / distance : 1.0;
      next.x += share * dx;
      next.y += share * dy;
      const double turn = max_yaw_rate_ * dt;
      next.yaw = normalizeAngle(
        next.yaw + std::clamp(normalizeAngle(map_to_base.yaw - next.yaw), -turn, turn));
      pose_ = next;
    }
    last_odom_to_base_ = odom_to_base;
    return *pose_;
  }

private:
  double max_speed_;
  double max_yaw_rate_;
  std::optional<Pose2D> pose_;
  Pose2D last_odom_to_base_;
};

// Ramps the map-frame command with bounded acceleration and jerk, from a base at rest.
// x and y share one profile (phase synchronization), so the direction of travel holds
// while the speed changes. Yaw ramps on its own.
class CommandRamp
{
public:
  CommandRamp(
    double period, double linear_acceleration, double linear_jerk,
    double angular_acceleration, double angular_jerk)
  : linear_(period), angular_(period)
  {
    linear_input_.control_interface = ruckig::ControlInterface::Velocity;
    linear_input_.synchronization = ruckig::Synchronization::Phase;
    // Velocity control ignores the positions and the velocity limit. They are set only
    // because the constructor leaves them uninitialized.
    linear_input_.current_position = linear_input_.target_position = {0.0, 0.0};
    linear_input_.max_velocity = {1.0, 1.0};
    linear_input_.max_acceleration = {linear_acceleration, linear_acceleration};
    linear_input_.max_jerk = {linear_jerk, linear_jerk};
    angular_input_.control_interface = ruckig::ControlInterface::Velocity;
    angular_input_.current_position = angular_input_.target_position = {0.0};
    angular_input_.max_velocity = {1.0};
    angular_input_.max_acceleration = {angular_acceleration};
    angular_input_.max_jerk = {angular_jerk};
  }

  // Steps dt seconds toward the target, or holds the command when no time has passed.
  // Returns why Ruckig refused the target, which a target that is not a number causes.
  std::optional<std::string> step(
    const std::array<double, 3> & target, double dt, std::array<double, 3> & command)
  {
    if (dt > 0.0) {
      linear_.delta_time = dt;
      angular_.delta_time = dt;
      linear_input_.target_velocity = {target[0], target[1]};
      angular_input_.target_velocity = {target[2]};
      const ruckig::Result linear = linear_.update(linear_input_, linear_output_);
      if (linear < 0) {
        return refusal("linear", linear, target);
      }
      const ruckig::Result angular = angular_.update(angular_input_, angular_output_);
      if (angular < 0) {
        return refusal("angular", angular, target);
      }
      linear_output_.pass_to_input(linear_input_);
      angular_output_.pass_to_input(angular_input_);
    }
    command = {linear_input_.current_velocity[0], linear_input_.current_velocity[1],
      angular_input_.current_velocity[0]};
    return std::nullopt;
  }

private:
  static std::string refusal(
    const char * ramp, ruckig::Result result, const std::array<double, 3> & target)
  {
    return std::string("the ") + ramp + " command ramp refused (" + std::to_string(target[0]) +
           ", " + std::to_string(target[1]) + ", " + std::to_string(target[2]) +
           ") with Ruckig result " + std::to_string(static_cast<int>(result));
  }

  ruckig::Ruckig<2> linear_;
  ruckig::Ruckig<1> angular_;
  ruckig::InputParameter<2> linear_input_;
  ruckig::InputParameter<1> angular_input_;
  ruckig::OutputParameter<2> linear_output_;
  ruckig::OutputParameter<1> angular_output_;
};
}  // namespace

class WholeBodyBaseFollower : public rclcpp::Node
{
public:
  WholeBodyBaseFollower()
  : Node("whole_body_base_follower")
  {
    joint_name_ = declare_parameter<std::string>("joint_name", "virtual_joint");
    map_frame_ = declare_parameter<std::string>("map_frame", "map");
    odom_frame_ = declare_parameter<std::string>("odom_frame", "odom");
    base_frame_ = declare_parameter<std::string>("base_frame", "base_footprint");
    control_rate_ = declare_parameter<double>("control_rate", 50.0);
    // The plan's velocities carry the motion, so the feedback only has to remove lag. At
    // 1.5 a base that the collision monitor slows to half of each command lags a 0.12 m/s
    // plan by about 8.5 cm, whatever its length, and closes that within goal_settle_time
    // once the plan ends. Localization corrections reach the feedback through the steered
    // pose, at max_correction_speed, so the gain does not turn them into steps.
    position_gain_ = declare_parameter<double>("position_gain", 1.5);
    yaw_gain_ = declare_parameter<double>("yaw_gain", 1.5);
    max_linear_speed_ = declare_parameter<double>("max_linear_speed", 0.25);
    max_angular_speed_ = declare_parameter<double>("max_angular_speed", 0.6);
    // How fast the steered pose takes up a move of map -> odom. Above the drift that
    // wheel slip adds at the plan's speeds, and slow enough that an AMCL correction of a
    // few centimetres changes the command gradually.
    max_correction_speed_ = declare_parameter<double>("max_correction_speed", 0.05);
    max_correction_yaw_rate_ = declare_parameter<double>("max_correction_yaw_rate", 0.1);
    // Above the plan's own limits (0.2 m/s^2 and 0.4 rad/s^2 in joint_limits.yaml), so
    // the ramp only rounds off the plan's acceleration steps and leaves the feedback room
    // to correct.
    max_linear_acceleration_ = declare_parameter<double>("max_linear_acceleration", 0.3);
    max_linear_jerk_ = declare_parameter<double>("max_linear_jerk", 1.0);
    max_angular_acceleration_ = declare_parameter<double>("max_angular_acceleration", 0.6);
    max_angular_jerk_ = declare_parameter<double>("max_angular_jerk", 2.0);
    // Errors inside these bands get no feedback, so localization noise at rest commands
    // nothing. Well inside the goal tolerances below.
    position_deadband_ = declare_parameter<double>("position_deadband", 0.005);
    yaw_deadband_ = declare_parameter<double>("yaw_deadband", 0.01);
    const std::array<std::pair<const char *, double>, 7> positive = {{
      {"control_rate", control_rate_}, {"max_linear_speed", max_linear_speed_},
      {"max_angular_speed", max_angular_speed_},
      {"max_linear_acceleration", max_linear_acceleration_},
      {"max_linear_jerk", max_linear_jerk_},
      {"max_angular_acceleration", max_angular_acceleration_},
      {"max_angular_jerk", max_angular_jerk_}}};
    for (const auto & [name, value] : positive) {
      if (!std::isfinite(value) || value <= 0.0) {
        throw std::invalid_argument(std::string(name) + " must be positive and finite");
      }
    }
    const std::array<std::pair<const char *, double>, 6> non_negative = {{
      {"position_gain", position_gain_}, {"yaw_gain", yaw_gain_},
      {"max_correction_speed", max_correction_speed_},
      {"max_correction_yaw_rate", max_correction_yaw_rate_},
      {"position_deadband", position_deadband_}, {"yaw_deadband", yaw_deadband_}}};
    for (const auto & [name, value] : non_negative) {
      if (!std::isfinite(value) || value < 0.0) {
        throw std::invalid_argument(std::string(name) + " must be zero or more, and finite");
      }
    }
    start_position_tolerance_ = declare_parameter<double>("start_position_tolerance", 0.05);
    start_yaw_tolerance_ = declare_parameter<double>("start_yaw_tolerance", 0.1);
    // The collision monitor's PolygonSlow (ratio 0.8) leaves 0.2 m/s of max_linear_speed,
    // above the plan's fastest base speed of 0.17 m/s on a diagonal, so a slowdown alone
    // keeps the base on the plan. A ratio below about 0.7 makes the base fall behind until
    // this abort: raise max_linear_speed with it. FootprintApproach slows the base when it
    // heads for an obstacle within about 0.2 m, so a plan that ends that close to one can
    // lag into this abort or the stall check.
    abort_position_error_ = declare_parameter<double>("abort_position_error", 0.25);
    abort_yaw_error_ = declare_parameter<double>("abort_yaw_error", 0.35);
    goal_position_tolerance_ = declare_parameter<double>("goal_position_tolerance", 0.02);
    goal_yaw_tolerance_ = declare_parameter<double>("goal_yaw_tolerance", 0.03);
    goal_settle_time_ = declare_parameter<double>("goal_settle_time", 3.0);
    max_transform_age_ = declare_parameter<double>("max_transform_age", 0.5);
    // Wall time. At the planned 0.12 m/s the base covers about 24 cm in this time, and
    // a machine under load can stall a healthy commander for a second.
    commander_timeout_ = declare_parameter<double>("commander_timeout", 2.0);
    // Seconds between transform stamps. A base that lags by more than the errors below,
    // and covered less than a tenth of them over this window, is not moving under the
    // commands.
    stall_time_ = declare_parameter<double>("stall_time", 0.5);
    stall_error_ = declare_parameter<double>("stall_error", 0.05);
    stall_yaw_error_ = declare_parameter<double>("stall_yaw_error", 0.1);

    tf_buffer_ = std::make_shared<tf2_ros::Buffer>(get_clock());
    tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_buffer_);

    // Their own group and a second executor thread, so that these still arrive while
    // handleGoal() waits for the collision monitor's answer.
    rclcpp::SubscriptionOptions options;
    options.callback_group = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);

    const auto event_topic =
      declare_parameter<std::string>("event_topic", "/trajectory_execution_event");
    commander_topic_ =
      declare_parameter<std::string>("commander_topic", "/whole_body/commander_alive");
    cmd_pub_ = create_publisher<geometry_msgs::msg::TwistStamped>(
      declare_parameter<std::string>("cmd_topic", "/cmd_vel_smoothed"), 10);
    event_pub_ = create_publisher<std_msgs::msg::String>(event_topic, 10);
    monitor_sub_ = create_subscription<CollisionMonitorState>(
      declare_parameter<std::string>("monitor_state_topic", "/collision_monitor_state"), 10,
      [this](CollisionMonitorState::ConstSharedPtr msg) {
        monitor_stop_ = msg->action_type == CollisionMonitorState::STOP;
        if (monitor_stop_) {
          std::lock_guard<std::mutex> lock(monitor_mutex_);
          monitor_polygon_ = msg->polygon_name;
        }
      },
      options);
    // This node hears its own events too, and one that arrives late would end the next goal.
    event_sub_ = create_subscription<std_msgs::msg::String>(
      event_topic, 10,
      [this](std_msgs::msg::String::ConstSharedPtr msg, const rclcpp::MessageInfo & info) {
        if (msg->data == "stop" && !fromOwnEventPublisher(info)) {
          stop_requested_ = true;
        }
      },
      options);
    commander_sub_ = create_subscription<std_msgs::msg::Bool>(
      commander_topic_, 10,
      [this](std_msgs::msg::Bool::ConstSharedPtr msg) {
        last_heartbeat_ = std::chrono::steady_clock::now().time_since_epoch().count();
        commander_executing_ = msg->data;
        stop_sent_since_beat_ = false;
      },
      options);
    silence_timer_ = create_wall_timer(
      std::chrono::milliseconds(100),
      [this]() {
        if (commander_executing_ && !commanderAlive() && sendStopEvent()) {
          RCLCPP_ERROR(
            get_logger(), "The commander stopped reporting on %s during a motion: stop sent",
            commander_topic_.c_str());
        }
      },
      options.callback_group);

    server_ = rclcpp_action::create_server<FollowJointTrajectory>(
      this, "/base_controller/follow_joint_trajectory",
      [this](const rclcpp_action::GoalUUID &, FollowJointTrajectory::Goal::ConstSharedPtr goal) {
        return handleGoal(*goal);
      },
      [](const std::shared_ptr<GoalHandle>) {
        return rclcpp_action::CancelResponse::ACCEPT;
      },
      [this](const std::shared_ptr<GoalHandle> goal_handle) {
        if (worker_.joinable()) {
          worker_.join();
        }
        worker_ = std::thread([this, goal_handle]() {
              execute(goal_handle);
              busy_ = false;
            });
      });
    RCLCPP_INFO(get_logger(), "Serving /base_controller/follow_joint_trajectory");
  }

  ~WholeBodyBaseFollower() override
  {
    if (worker_.joinable()) {
      worker_.join();
    }
  }

private:
  // A rejected goal stops the MoveIt dispatch here, because base_controller sorts
  // first, so the arm and the lift never start. Bad goals are therefore refused now
  // and not aborted after acceptance.
  rclcpp_action::GoalResponse handleGoal(const FollowJointTrajectory::Goal & goal)
  {
    bool expected = false;
    if (!busy_.compare_exchange_strong(expected, true)) {
      RCLCPP_WARN(get_logger(), "Rejected: a base trajectory is already running");
      return rclcpp_action::GoalResponse::REJECT;
    }
    std::string problem;
    if (!parseTrajectory(goal, problem) || !startPoseMatches(problem) ||
      !commanderReady(problem) || !monitorAllowsMotion(problem))
    {
      RCLCPP_WARN(get_logger(), "Rejected: %s", problem.c_str());
      busy_ = false;
      return rclcpp_action::GoalResponse::REJECT;
    }
    stop_requested_ = false;
    return rclcpp_action::GoalResponse::ACCEPT_AND_EXECUTE;
  }

  bool commanderAlive() const
  {
    const auto age = std::chrono::steady_clock::now().time_since_epoch().count() -
      last_heartbeat_.load();
    return std::chrono::duration<double>(std::chrono::steady_clock::duration(age)).count() <=
           commander_timeout_;
  }

  bool commanderReady(std::string & problem) const
  {
    if (commanderAlive()) {
      return true;
    }
    problem = "no heartbeat from the commander on " + commander_topic_;
    return false;
  }

  // The monitor reports a change only, and looks at its sensors only when a command
  // arrives, so a STOP on record can be long over, and no state message would ever say so
  // while the base sits idle. A zero command makes it look again. Without this, one STOP
  // would refuse every later goal, because no goal means no command.
  bool monitorAllowsMotion(std::string & problem)
  {
    if (!monitor_stop_) {
      return true;
    }
    publishTwist(0.0, 0.0, 0.0);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    while (monitor_stop_ && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    if (!monitor_stop_) {
      return true;
    }
    std::lock_guard<std::mutex> lock(monitor_mutex_);
    problem = "collision monitor stop on polygon " + monitor_polygon_;
    return false;
  }

  bool parseTrajectory(const FollowJointTrajectory::Goal & goal, std::string & problem)
  {
    const auto & trajectory = goal.multi_dof_trajectory;
    if (trajectory.joint_names.size() != 1 || trajectory.joint_names[0] != joint_name_) {
      problem = "the goal must carry only " + joint_name_ + " in multi_dof_trajectory";
      return false;
    }
    if (trajectory.points.empty()) {
      problem = "the base trajectory has no points";
      return false;
    }
    std::vector<TrajectorySample> samples;
    samples.reserve(trajectory.points.size());
    for (const auto & point : trajectory.points) {
      if (point.transforms.size() != 1) {
        problem = "a base trajectory point does not have exactly one transform";
        return false;
      }
      TrajectorySample sample;
      sample.time = rclcpp::Duration(point.time_from_start).seconds();
      if (!samples.empty() && sample.time < samples.back().time) {
        problem = "the base trajectory times go backwards";
        return false;
      }
      sample.pose.x = point.transforms[0].translation.x;
      sample.pose.y = point.transforms[0].translation.y;
      tf2::Quaternion rotation;
      tf2::fromMsg(point.transforms[0].rotation, rotation);
      sample.pose.yaw = tf2::getYaw(rotation);
      if (!point.velocities.empty()) {
        // MoveIt writes planar velocities in the map frame.
        sample.vx = point.velocities[0].linear.x;
        sample.vy = point.velocities[0].linear.y;
        sample.vyaw = point.velocities[0].angular.z;
      }
      // Every comparison with NaN is false, so no later check would catch one.
      if (!std::isfinite(sample.pose.x) || !std::isfinite(sample.pose.y) ||
        !std::isfinite(sample.pose.yaw) || !std::isfinite(sample.vx) ||
        !std::isfinite(sample.vy) || !std::isfinite(sample.vyaw))
      {
        problem = "a base trajectory point is not finite";
        return false;
      }
      samples.push_back(sample);
    }
    samples_ = std::move(samples);
    return true;
  }

  bool startPoseMatches(std::string & problem)
  {
    const auto location = lookupBase();
    if (!location) {
      problem = transformProblem();
      return false;
    }
    const Pose2D current = location->inMap();
    const Pose2D & start = samples_.front().pose;
    const double position_error = std::hypot(start.x - current.x, start.y - current.y);
    const double yaw_error = std::fabs(normalizeAngle(start.yaw - current.yaw));
    if (position_error > start_position_tolerance_ || yaw_error > start_yaw_tolerance_) {
      problem = "the base is " + std::to_string(position_error) + " m and " +
        std::to_string(yaw_error) + " rad away from the trajectory start";
      return false;
    }
    return true;
  }

  struct BaseLocation
  {
    Pose2D odom_to_base;
    Pose2D map_to_odom;
    // When odometry put the base at odom_to_base.
    rclcpp::Time stamp;

    Pose2D inMap() const {return compose(map_to_odom, odom_to_base);}
  };

  std::string transformProblem() const
  {
    return "no fresh transform from " + map_frame_ + " through " + odom_frame_ + " to " +
           base_frame_;
  }

  // The two transforms are looked up apart, each at its latest, because they come at
  // different rates and AMCL stamps its map -> odom ahead of time. A static map -> odom
  // carries no stamp and never goes stale.
  std::optional<BaseLocation> lookupBase()
  {
    try {
      const auto odom =
        tf_buffer_->lookupTransform(odom_frame_, base_frame_, tf2::TimePointZero);
      const auto map =
        tf_buffer_->lookupTransform(map_frame_, odom_frame_, tf2::TimePointZero);
      const rclcpp::Time now_time = now();
      const rclcpp::Time odom_stamp(odom.header.stamp, now_time.get_clock_type());
      const rclcpp::Time map_stamp(map.header.stamp, now_time.get_clock_type());
      if ((now_time - odom_stamp).seconds() > max_transform_age_ ||
        (map_stamp.nanoseconds() != 0 &&
        (now_time - map_stamp).seconds() > max_transform_age_))
      {
        return std::nullopt;
      }
      return BaseLocation{toPose2D(odom.transform), toPose2D(map.transform), odom_stamp};
    } catch (const tf2::TransformException &) {
      return std::nullopt;
    }
  }

  void publishTwist(double vx, double vy, double vyaw)
  {
    geometry_msgs::msg::TwistStamped command;
    command.header.stamp = now();
    command.header.frame_id = base_frame_;
    command.twist.linear.x = vx;
    command.twist.linear.y = vy;
    command.twist.angular.z = vyaw;
    cmd_pub_->publish(command);
  }

  // The collision monitor only acts on incoming commands, and a silent input keeps
  // the last command alive for cmd_vel_timeout, so a stop is sent as explicit zeros.
  void publishStop()
  {
    for (int i = 0; i < 5; ++i) {
      publishTwist(0.0, 0.0, 0.0);
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
  }

  bool fromOwnEventPublisher(const rclcpp::MessageInfo & info) const
  {
    bool same = false;
    const rmw_gid_t own = event_pub_->get_gid();
    if (rmw_compare_gids_equal(&info.get_rmw_message_info().publisher_gid, &own, &same) !=
      RMW_RET_OK)
    {
      return false;
    }
    return same;
  }

  // One event per heartbeat period at most. Every event this node sends could reach a later
  // goal, because an event carries no time, and move_group acts on the first one.
  bool sendStopEvent()
  {
    if (stop_sent_since_beat_.exchange(true)) {
      return false;
    }
    std_msgs::msg::String event;
    event.data = "stop";
    event_pub_->publish(event);
    return true;
  }

  // The first zero command goes out before the event, because the base is what can hit
  // something. An abort caused by an incoming event sends none: move_group heard it too.
  void abortAll(
    const std::shared_ptr<GoalHandle> & goal_handle, const std::string & reason,
    bool announce = true)
  {
    publishTwist(0.0, 0.0, 0.0);
    if (announce) {
      sendStopEvent();
    }
    for (int i = 0; i < 4; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      publishTwist(0.0, 0.0, 0.0);
    }
    auto result = std::make_shared<FollowJointTrajectory::Result>();
    result->error_code = FollowJointTrajectory::Result::PATH_TOLERANCE_VIOLATED;
    result->error_string = reason;
    goal_handle->abort(result);
    RCLCPP_ERROR(get_logger(), "Aborted: %s", reason.c_str());
  }

  void execute(const std::shared_ptr<GoalHandle> goal_handle)
  {
    const rclcpp::Time start = now();
    const double duration = samples_.back().time;
    auto feedback = std::make_shared<FollowJointTrajectory::Feedback>();
    feedback->multi_dof_joint_names = {joint_name_};
    rclcpp::WallRate rate(control_rate_);
    int tick = 0;
    // The stall window runs on transform stamps. A transform that stops updating keeps
    // its last pose in the buffer, and that is a stale transform, not a stalled base.
    std::optional<Pose2D> window_pose;
    rclcpp::Time window_stamp(0, 0, RCL_ROS_TIME);
    // Each goal starts from a base at rest.
    CommandRamp ramp(
      1.0 / control_rate_, max_linear_acceleration_, max_linear_jerk_,
      max_angular_acceleration_, max_angular_jerk_);
    SteeredPose steered(max_correction_speed_, max_correction_yaw_rate_);
    rclcpp::Time last_tick = start;

    while (rclcpp::ok()) {
      if (goal_handle->is_canceling()) {
        publishStop();
        auto result = std::make_shared<FollowJointTrajectory::Result>();
        result->error_string = "canceled";
        goal_handle->canceled(result);
        RCLCPP_INFO(get_logger(), "Canceled");
        return;
      }
      if (stop_requested_) {
        abortAll(goal_handle, "a stop was requested on trajectory_execution_event", false);
        return;
      }
      if (!commanderAlive()) {
        abortAll(goal_handle, "the commander stopped reporting on " + commander_topic_);
        return;
      }
      if (monitor_stop_) {
        std::string polygon;
        {
          std::lock_guard<std::mutex> lock(monitor_mutex_);
          polygon = monitor_polygon_;
        }
        abortAll(goal_handle, "collision monitor stop on polygon " + polygon);
        return;
      }
      const auto location = lookupBase();
      if (!location) {
        abortAll(goal_handle, transformProblem());
        return;
      }
      const Pose2D current = location->inMap();
      const rclcpp::Time & pose_stamp = location->stamp;

      const rclcpp::Time tick_time = now();
      const double elapsed = std::max(0.0, (tick_time - start).seconds());
      const double dt = std::clamp((tick_time - last_tick).seconds(), 0.0, 0.1);
      last_tick = tick_time;
      // The pose is compared with where the plan was when odometry measured it, so the
      // transform's latency does not read as lag. The plan's velocity is the current one.
      const double pose_time = std::clamp((pose_stamp - start).seconds(), 0.0, elapsed);
      const Pose2D target = sampleAt(samples_, pose_time).pose;
      const TrajectorySample desired = sampleAt(samples_, elapsed);
      const double position_error = std::hypot(target.x - current.x, target.y - current.y);
      const double error_yaw = normalizeAngle(target.yaw - current.yaw);

      if (position_error > abort_position_error_ || std::fabs(error_yaw) > abort_yaw_error_) {
        abortAll(
          goal_handle, "tracking error " + std::to_string(position_error) + " m, " +
          std::to_string(error_yaw) + " rad");
        return;
      }

      // The commands correct the steered pose's error, not the localized pose's.
      const Pose2D & base = steered.update(location->odom_to_base, current, dt);
      const double steer_x = target.x - base.x;
      const double steer_y = target.y - base.y;
      const double steer_distance = std::hypot(steer_x, steer_y);
      const double steer_yaw = normalizeAngle(target.yaw - base.yaw);

      if (!window_pose || pose_stamp < window_stamp) {
        window_pose = current;
        window_stamp = pose_stamp;
      }
      if ((pose_stamp - window_stamp).seconds() >= stall_time_) {
        // Lag is judged on the steered pose, because that is what the commands act on. A
        // localization correction that it has yet to take up asks for little motion, and
        // a base that carries out those commands is not stalled.
        const bool lagging =
          steer_distance > stall_error_ || std::fabs(steer_yaw) > stall_yaw_error_;
        const double moved = std::hypot(current.x - window_pose->x, current.y - window_pose->y);
        const double turned = std::fabs(normalizeAngle(current.yaw - window_pose->yaw));
        if (lagging && moved < 0.1 * stall_error_ && turned < 0.1 * stall_yaw_error_) {
          abortAll(
            goal_handle, "the base is not moving under its commands (" +
            std::to_string(steer_distance) + " m, " + std::to_string(steer_yaw) +
            " rad behind): a collision monitor stop or a dead command path");
          return;
        }
        window_pose = current;
        window_stamp = pose_stamp;
      }
      if (elapsed >= duration) {
        // Against the plan's end, and only on a transform from after it: an earlier one
        // shows where the base was, not where it ended.
        const Pose2D & end = samples_.back().pose;
        const double end_error = std::hypot(end.x - current.x, end.y - current.y);
        const double end_yaw_error = normalizeAngle(end.yaw - current.yaw);
        if ((pose_stamp - start).seconds() >= duration &&
          end_error <= goal_position_tolerance_ &&
          std::fabs(end_yaw_error) <= goal_yaw_tolerance_)
        {
          publishStop();
          auto result = std::make_shared<FollowJointTrajectory::Result>();
          result->error_code = FollowJointTrajectory::Result::SUCCESSFUL;
          goal_handle->succeed(result);
          RCLCPP_INFO(
            get_logger(), "Done with %.3f m and %.3f rad of error", end_error,
            std::fabs(end_yaw_error));
          return;
        }
        if (elapsed >= duration + goal_settle_time_) {
          abortAll(
            goal_handle, "did not settle: " + std::to_string(end_error) + " m, " +
            std::to_string(end_yaw_error) + " rad");
          return;
        }
      }

      // Map-frame velocity, ramped, then rotated into the body frame.
      const double share = steer_distance > 0.0 ?
        outsideDeadband(steer_distance, position_deadband_) / steer_distance : 0.0;
      double vx = desired.vx + position_gain_ * share * steer_x;
      double vy = desired.vy + position_gain_ * share * steer_y;
      const double speed = std::hypot(vx, vy);
      if (speed > max_linear_speed_) {
        vx *= max_linear_speed_ / speed;
        vy *= max_linear_speed_ / speed;
      }
      const double vyaw = std::clamp(
        desired.vyaw + yaw_gain_ * outsideDeadband(steer_yaw, yaw_deadband_),
        -max_angular_speed_, max_angular_speed_);
      std::array<double, 3> command{};
      if (const auto refusal = ramp.step({vx, vy, vyaw}, dt, command)) {
        abortAll(goal_handle, *refusal);
        return;
      }
      const double cos_yaw = std::cos(base.yaw);
      const double sin_yaw = std::sin(base.yaw);
      publishTwist(
        cos_yaw * command[0] + sin_yaw * command[1],
        -sin_yaw * command[0] + cos_yaw * command[1], command[2]);

      if (++tick % 5 == 0) {
        feedback->header.stamp = now();
        goal_handle->publish_feedback(feedback);
      }
      rate.sleep();
    }
    publishStop();
  }

  std::string joint_name_;
  std::string map_frame_;
  std::string odom_frame_;
  std::string base_frame_;
  double control_rate_{50.0};
  double position_gain_{1.5};
  double yaw_gain_{1.5};
  double max_linear_speed_{0.25};
  double max_angular_speed_{0.6};
  double max_correction_speed_{0.05};
  double max_correction_yaw_rate_{0.1};
  double max_linear_acceleration_{0.3};
  double max_linear_jerk_{1.0};
  double max_angular_acceleration_{0.6};
  double max_angular_jerk_{2.0};
  double position_deadband_{0.005};
  double yaw_deadband_{0.01};
  double start_position_tolerance_{0.05};
  double start_yaw_tolerance_{0.1};
  double abort_position_error_{0.25};
  double abort_yaw_error_{0.35};
  double goal_position_tolerance_{0.02};
  double goal_yaw_tolerance_{0.03};
  double goal_settle_time_{3.0};
  double max_transform_age_{0.5};
  double commander_timeout_{2.0};
  double stall_time_{0.5};
  double stall_error_{0.05};
  double stall_yaw_error_{0.1};
  std::string commander_topic_;

  std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;
  rclcpp::Publisher<geometry_msgs::msg::TwistStamped>::SharedPtr cmd_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr event_pub_;
  rclcpp::Subscription<CollisionMonitorState>::SharedPtr monitor_sub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr event_sub_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr commander_sub_;
  rclcpp::TimerBase::SharedPtr silence_timer_;
  rclcpp_action::Server<FollowJointTrajectory>::SharedPtr server_;

  std::vector<TrajectorySample> samples_;
  std::atomic<bool> busy_{false};
  std::atomic<bool> monitor_stop_{false};
  std::atomic<bool> stop_requested_{false};
  std::atomic<bool> commander_executing_{false};
  std::atomic<bool> stop_sent_since_beat_{false};
  // steady_clock ticks. A start far in the past makes every check fail until the first beat.
  std::atomic<std::chrono::steady_clock::rep> last_heartbeat_{
    std::chrono::steady_clock::duration::min().count() / 2};
  std::mutex monitor_mutex_;
  std::string monitor_polygon_;
  std::thread worker_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<WholeBodyBaseFollower>();
  rclcpp::executors::MultiThreadedExecutor executor(rclcpp::ExecutorOptions(), 2);
  executor.add_node(node);
  executor.spin();
  rclcpp::shutdown();
  return 0;
}
