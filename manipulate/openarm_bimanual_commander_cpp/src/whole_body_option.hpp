// Whole-body option of the bimanual commander.
//
// A caller selects this path per request by sending group_name whole_body_left
// or whole_body_right on GoToPose or GoToPoseQuaternion. Every other group name
// keeps the existing path and cannot command the base, because those groups have
// no base variables. See docs/guides/manipulation.md.
//
// A whole-body goal is frozen in map when it arrives. The current base pose is
// tried first through the matching *_arm_lift group, so a reachable target does
// not move the base. What follows depends on whole_body_ik_solver.
//
// full_body (the default): one joint state for the base, the lift and the arm comes
// from the damped least squares solver in dls_ik.hpp, with the base and the lift held
// near where they stand and the arm drawn toward the rest state in the null space of
// the hand task. The arm-only attempt runs the same solver with the base held, and then
// TRAC-IK, which reaches the goals that need an arm joint on its stop. The whole-body
// group plans to that state with RRTConnect. A solution that is not usable,
// or a plan that fails, falls back to the sampled path below.
//
// sampled: base poses are sampled so that the arm's shoulder stands behind the hand,
// the ones with a usable IK solution are ranked by the weighted cost in
// whole_body_goal.hpp, and they are planned to with the whole-body group, cheapest
// first.
//
// Every refusal is an accepted goal followed by an abort with a reason in the
// status string, because a rejected goal gives the client no reason.

#pragma once

#include <action_msgs/msg/goal_status.hpp>
#include <action_msgs/msg/goal_status_array.hpp>
#include <control_msgs/action/follow_joint_trajectory.hpp>
#include <geometry_msgs/msg/pose.hpp>
#include <geometry_msgs/msg/transform.hpp>
#include <moveit/move_group_interface/move_group_interface.hpp>
#include <moveit_msgs/msg/move_it_error_codes.hpp>
#include <moveit_msgs/msg/planning_scene_components.hpp>
#include <moveit_msgs/msg/robot_state.hpp>
#include <moveit_msgs/srv/get_planning_scene.hpp>
#include <moveit_msgs/srv/get_position_ik.hpp>
#include <moveit_msgs/srv/get_state_validity.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <rmw/types.h>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_srvs/srv/empty.hpp>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2/LinearMath/Vector3.h>
#include <tf2/exceptions.h>
#include <tf2/utils.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <tf2_ros/buffer.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <future>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "collision_matrix_edit.hpp"
#include "dls_ik_moveit.hpp"
#include "whole_body_goal.hpp"

class WholeBodyOption
{
public:
    using MoveGroupInterface = moveit::planning_interface::MoveGroupInterface;
    using FollowJointTrajectory = control_msgs::action::FollowJointTrajectory;
    using BasePose = std::array<double, 3>;  // x, y, yaw in map
    using CancelCheck = std::function<bool()>;
    // Holds a motion slot until it is destroyed. Null when the motion is refused. A ticket
    // can outlive this object in an execution thread, so it keeps the slot state alive.
    using MotionTicket = std::shared_ptr<void>;

    struct Outcome
    {
        bool success{false};
        bool canceled{false};
        std::string status;
    };

    static bool isWholeBodyName(const std::string & group_name)
    {
        return group_name == "whole_body_left" || group_name == "whole_body_right";
    }

    // GetEEPose and GetJointStates on a whole-body name answer for the arm and
    // lift, because clients ask right after a whole-body goal.
    static std::string queryGroupFor(const std::string & group_name)
    {
        if (group_name == "whole_body_left") return "left_arm_lift";
        if (group_name == "whole_body_right") return "right_arm_lift";
        return group_name;
    }

    WholeBodyOption(
        std::shared_ptr<rclcpp::Node> node,
        rclcpp::CallbackGroup::SharedPtr callback_group,
        std::shared_ptr<tf2_ros::Buffer> tf_buffer,
        rclcpp::Client<moveit_msgs::srv::GetPlanningScene>::SharedPtr get_planning_scene,
        moveit::core::RobotModelConstPtr model,
        std::function<void()> on_motion_success)
    : node_(std::move(node)),
      callback_group_(std::move(callback_group)),
      tf_buffer_(std::move(tf_buffer)),
      get_planning_scene_(std::move(get_planning_scene)),
      model_(model),
      on_motion_success_(std::move(on_motion_success)),
      rng_(std::random_device{}())
    {
        base_mode_ = node_->declare_parameter<std::string>("base_mode", "fixed");
        planner_id_ = node_->declare_parameter<std::string>("whole_body_planner_id", "RRTConnectWholeBody");
        planning_time_ = node_->declare_parameter<double>("whole_body_planning_time", 5.0);
        velocity_scaling_ = node_->declare_parameter<double>("whole_body_velocity_scaling", 1.0);
        acceleration_scaling_ = node_->declare_parameter<double>("whole_body_acceleration_scaling", 1.0);
        goal_joint_tolerance_ = node_->declare_parameter<double>("whole_body_goal_joint_tolerance", 0.001);
        execution_margin_ = node_->declare_parameter<double>("whole_body_execution_margin", 15.0);
        // Validated here too, because a launch-file value does not pass the parameter
        // callback, and a bad rest state or weight would otherwise only show in the plans.
        const whole_body_goal::Weights defaults;
        node_->declare_parameter<std::string>("whole_body_rest_state", rest_state_);
        node_->declare_parameter<double>("whole_body_weight_base_xy", defaults.base_xy);
        node_->declare_parameter<double>("whole_body_weight_base_yaw", defaults.base_yaw);
        node_->declare_parameter<double>("whole_body_weight_lift", defaults.lift);
        node_->declare_parameter<double>("whole_body_weight_facing", defaults.facing);
        node_->declare_parameter<std::vector<double>>(
            "whole_body_weight_arm_joints", std::vector<double>(defaults.arm.begin(), defaults.arm.end()));
        // One weight for every arm joint, or seven, so the parameter takes either type.
        rcl_interfaces::msg::ParameterDescriptor rest_weight;
        rest_weight.dynamic_typing = true;
        node_->declare_parameter("whole_body_weight_rest", rclcpp::ParameterValue(defaults.rest[0]), rest_weight);
        node_->declare_parameter<int64_t>("whole_body_candidates", static_cast<int64_t>(max_candidates_));
        node_->declare_parameter<double>("whole_body_max_view_angle", max_view_angle_);
        node_->declare_parameter<std::string>("whole_body_view_frame", view_frame_);
        node_->declare_parameter<std::string>("whole_body_ik_solver", ik_solver_);
        const auto goal_parameters = node_->get_parameters(
            {"whole_body_rest_state", "whole_body_weight_base_xy", "whole_body_weight_base_yaw",
             "whole_body_weight_lift", "whole_body_weight_facing", "whole_body_weight_arm_joints",
             "whole_body_weight_rest", "whole_body_candidates", "whole_body_max_view_angle",
             "whole_body_view_frame", "whole_body_ik_solver"});
        for (const auto & p : goal_parameters) {
            std::string reason;
            if (!validateParameter(p, reason)) throw std::invalid_argument(reason);
        }
        applyParameters(goal_parameters);

        if (base_mode_ != "fixed") {
            state_validity_ = node_->create_client<moveit_msgs::srv::GetStateValidity>(
                "/check_state_validity", rclcpp::ServicesQoS(), callback_group_);
            clear_octomap_ = node_->create_client<std_srvs::srv::Empty>(
                "/clear_octomap", rclcpp::ServicesQoS(), callback_group_);
            rclcpp::SubscriptionOptions state_options;
            state_options.callback_group = callback_group_;
            joint_state_sub_ = node_->create_subscription<sensor_msgs::msg::JointState>(
                "/joint_states", rclcpp::SensorDataQoS().keep_last(5),
                [this](sensor_msgs::msg::JointState::ConstSharedPtr msg) {
                    std::lock_guard<std::mutex> lock(mutex_);
                    for (size_t i = 0; i < msg->name.size() && i < msg->position.size(); ++i) {
                        joint_positions_[msg->name[i]] = msg->position[i];
                    }
                },
                state_options);
        }

        // Group interfaces exist only on a whole_body bring-up whose model has
        // the base variables: an interface on a missing group aborts the process,
        // and fixed and map bring-ups should not pay for unused clients.
        if (base_mode_ != "whole_body") return;

        compute_ik_ = node_->create_client<moveit_msgs::srv::GetPositionIK>(
            "/compute_ik", rclcpp::ServicesQoS(), callback_group_);
        base_server_ = rclcpp_action::create_client<FollowJointTrajectory>(
            node_, "/base_controller/follow_joint_trajectory", callback_group_);

        rclcpp::SubscriptionOptions options;
        options.callback_group = callback_group_;
        for (const std::string action : {"navigate_to_pose", "navigate_through_poses", "follow_path"}) {
            nav2_status_subs_.push_back(node_->create_subscription<action_msgs::msg::GoalStatusArray>(
                "/" + action + "/_action/status", rclcpp::QoS(10).reliable().transient_local(),
                [this, action](
                    action_msgs::msg::GoalStatusArray::ConstSharedPtr msg, const rclcpp::MessageInfo & info) {
                    Nav2Status reported;
                    for (const auto & status : msg->status_list) {
                        reported.active = reported.active ||
                                          status.status == action_msgs::msg::GoalStatus::STATUS_ACCEPTED ||
                                          status.status == action_msgs::msg::GoalStatus::STATUS_EXECUTING ||
                                          status.status == action_msgs::msg::GoalStatus::STATUS_CANCELING;
                    }
                    const auto & gid = info.get_rmw_message_info().publisher_gid;
                    std::copy(std::begin(gid.data), std::end(gid.data), reported.server.begin());
                    std::lock_guard<std::mutex> lock(mutex_);
                    nav2_status_[action] = reported;
                },
                options));
        }

        // The execution manager waits for its controllers one after another and looks at an
        // aborted goal only when that controller's turn comes. An arm that aborts 1 s into a
        // 20 s plan would leave the base driving behind the wait for base_controller, so
        // execute() hears about an abort directly.
        for (const auto & [controller, joint] : controllerJoints()) {
            (void)joint;
            // Any client may ask a server for a goal's result by its UUID, and the result
            // carries the server's reason, which move_group logs but does not return.
            result_clients_[controller] = node_->create_client<GetResultService>(
                "/" + controller + "/follow_joint_trajectory/_action/get_result", rclcpp::ServicesQoS(),
                callback_group_);
            controller_status_subs_.push_back(node_->create_subscription<action_msgs::msg::GoalStatusArray>(
                "/" + controller + "/follow_joint_trajectory/_action/status",
                rclcpp::QoS(10).reliable().transient_local(),
                [this, controller = controller](action_msgs::msg::GoalStatusArray::ConstSharedPtr msg) {
                    std::lock_guard<std::mutex> lock(mutex_);
                    auto & goals = controller_goals_[controller];
                    goals.clear();
                    for (const auto & status : msg->status_list) {
                        const auto & uuid = status.goal_info.goal_id.uuid;
                        goals.insert(uuid);
                        // A status array keeps finished goals for a while, and another client
                        // can use a controller this plan does not. Only a goal that is new
                        // since the execution began, on a controller the plan uses, is one
                        // this execution sent. The server stamps a goal when it accepts it,
                        // which also rules out the late status of an older goal that never
                        // reached this list, and one accepted after the execution ended, which
                        // is not its cause. Another client's new goal on the same controller
                        // still counts during the execution: it preempts this execution's goal
                        // anyway. The first abort is kept, because the stop it causes can
                        // abort others.
                        const rclcpp::Time accepted(status.goal_info.stamp, RCL_ROS_TIME);
                        if (aborted_controller_.empty() &&
                            status.status == action_msgs::msg::GoalStatus::STATUS_ABORTED &&
                            watched_controllers_.count(controller) > 0 &&
                            goals_before_execution_.count(uuid) == 0 &&
                            accepted >= execution_started_ - rclcpp::Duration::from_seconds(0.1) &&
                            (!execution_ended_ || accepted <= *execution_ended_)) {
                            aborted_controller_ = controller;
                            aborted_goal_ = uuid;
                        }
                    }
                },
                options));
        }

        // The base follower refuses goals without this and stops a running one when it ends,
        // so a dead commander cannot leave the base driving. While a whole-body goal executes,
        // including one the arm reaches alone, the message is true, and the follower stops
        // move_group if it then ends, because a motion without a base goal would otherwise
        // run on unwatched. Arm-group goals do not set it. A wall timer, because this reports
        // on the process and not on the simulation. Beats go out under the motion lock, so
        // they keep the order of the changes they report (see execute()).
        alive_pub_ = node_->create_publisher<std_msgs::msg::Bool>("/whole_body/commander_alive", 10);
        alive_timer_ = node_->create_wall_timer(
            std::chrono::milliseconds(200),
            [this]() {
                std_msgs::msg::Bool beat;
                std::lock_guard<std::mutex> lock(motion_->mutex);
                beat.data = motion_->executing > 0;
                alive_pub_->publish(beat);
            },
            callback_group_);

        const std::vector<std::array<std::string, 7>> specs = {
            {"whole_body_left", "left_arm_lift", "openarm_left_hand", "openarm_left_link1", "right_arm",
             "openarm_right_joint1", "left_arm"},
            {"whole_body_right", "right_arm_lift", "openarm_right_hand", "openarm_right_link1", "left_arm",
             "openarm_left_joint1", "right_arm"}};
        for (const auto & spec : specs) {
            if (!model->hasJointModelGroup(spec[0])) continue;
            const auto & variables = model->getJointModelGroup(spec[0])->getVariableNames();
            if (std::find(variables.begin(), variables.end(), "virtual_joint/x") == variables.end()) continue;
            Entry entry;
            entry.body = std::make_shared<MoveGroupInterface>(node_, spec[0]);
            // A separate interface from the commander's, so that the tolerance set
            // here cannot leak into later arm goals.
            entry.arm = std::make_shared<MoveGroupInterface>(node_, spec[1]);
            entry.tip = spec[2];
            entry.shoulder = spec[3];
            // The other arm hangs in front of the base in its home pose, at table height, and
            // a whole-body goal does not move it. Its contacts are counted apart, so that a
            // failure can say when tucking it would help.
            entry.idle_arm = spec[4];
            if (const auto * joint = model->getJointModel(spec[5])) {
                for (const auto * link : joint->getDescendantLinkModels()) entry.idle_links.insert(link->getName());
            }
            entry.lift_held = spec[6];
            // The solver works in the model frame, so goals have to be frozen in it.
            if (model->getModelFrame() != "map") {
                RCLCPP_WARN(
                    node_->get_logger(), "whole_body_ik_solver full_body unavailable on %s: the model frame is '%s', "
                    "not map", spec[0].c_str(), model->getModelFrame().c_str());
            } else {
                try {
                    entry.chain = std::make_shared<dls_ik::MoveItChain>(model, spec[0], spec[2]);
                } catch (const std::exception & ex) {
                    RCLCPP_WARN(
                        node_->get_logger(), "whole_body_ik_solver full_body unavailable on %s: %s", spec[0].c_str(),
                        ex.what());
                }
            }
            entries_[spec[0]] = entry;
        }
        applyPlanningParameters();
        RCLCPP_INFO(node_->get_logger(), "Whole-body option ready for %zu group(s)", entries_.size());
    }

    // Called from the commander's parameter callback. Returns false with a reason
    // on an invalid value, and ignores parameters this class does not own.
    bool validateParameter(const rclcpp::Parameter & p, std::string & reason) const
    {
        const auto & name = p.get_name();
        if ((name == "whole_body_velocity_scaling" || name == "whole_body_acceleration_scaling") &&
            !(p.as_double() > 0.0 && p.as_double() <= 1.0)) {
            reason = name + " must be in (0, 1]";
            return false;
        }
        if ((name == "whole_body_planning_time" || name == "whole_body_goal_joint_tolerance" ||
             name == "whole_body_execution_margin") && !(p.as_double() > 0.0)) {
            reason = name + " must be positive";
            return false;
        }
        if (name == "base_mode") {
            reason = "base_mode is fixed at startup, because the robot model depends on it";
            return false;
        }
        if ((name == "whole_body_weight_base_xy" || name == "whole_body_weight_base_yaw" ||
             name == "whole_body_weight_lift" || name == "whole_body_weight_facing") &&
            !(std::isfinite(p.as_double()) && p.as_double() >= 0.0)) {
            reason = name + " must be zero or positive";
            return false;
        }
        if (name == "whole_body_weight_rest" && !restWeights(p)) {
            reason = name + " must be one weight for every arm joint, or " +
                     std::to_string(whole_body_goal::kArmJoints) +
                     " for joint1 to joint7, zero or positive and written as decimals (0.0, not 0)";
            return false;
        }
        if (name == "whole_body_weight_arm_joints") {
            const auto weights = p.as_double_array();
            const bool valid = weights.size() == whole_body_goal::kArmJoints &&
                               std::all_of(weights.begin(), weights.end(), [](double w) {
                                   return std::isfinite(w) && w >= 0.0;
                               });
            if (!valid) {
                reason = name + " must hold " + std::to_string(whole_body_goal::kArmJoints) +
                         " weights, zero or positive, for joint1 to joint7";
                return false;
            }
        }
        if (name == "whole_body_candidates" && p.as_int() < 1) {
            reason = name + " must be at least 1";
            return false;
        }
        if (name == "whole_body_max_view_angle" && !(p.as_double() > 0.0)) {
            reason = name + " must be above 0, and pi or more turns the limit off";
            return false;
        }
        if (name == "whole_body_view_frame" && p.as_string().empty()) {
            reason = name + " must name a frame";
            return false;
        }
        if (name == "whole_body_ik_solver" && p.as_string() != "full_body" && p.as_string() != "sampled") {
            reason = name + " must be full_body or sampled";
            return false;
        }
        if (name == "whole_body_rest_state") {
            for (const char * group : {"left_arm_lift", "right_arm_lift"}) {
                if (!model_->hasJointModelGroup(group)) continue;
                const auto & states = model_->getJointModelGroup(group)->getDefaultStateNames();
                if (std::find(states.begin(), states.end(), p.as_string()) == states.end()) {
                    reason = "whole_body_rest_state '" + p.as_string() + "' is not a named state of " + group;
                    return false;
                }
            }
        }
        return true;
    }

    // Applies one parameter call as a whole, under one lock, so a goal reads either the
    // values before it or the values after it, never a mix of the two.
    void applyParameters(const std::vector<rclcpp::Parameter> & params)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (const auto & p : params) {
            const auto & name = p.get_name();
            if (name == "whole_body_planner_id") planner_id_ = p.as_string();
            else if (name == "whole_body_planning_time") planning_time_ = p.as_double();
            else if (name == "whole_body_velocity_scaling") velocity_scaling_ = p.as_double();
            else if (name == "whole_body_acceleration_scaling") acceleration_scaling_ = p.as_double();
            else if (name == "whole_body_goal_joint_tolerance") goal_joint_tolerance_ = p.as_double();
            else if (name == "whole_body_execution_margin") execution_margin_ = p.as_double();
            else if (name == "whole_body_rest_state") rest_state_ = p.as_string();
            else if (name == "whole_body_weight_base_xy") weights_.base_xy = p.as_double();
            else if (name == "whole_body_weight_base_yaw") weights_.base_yaw = p.as_double();
            else if (name == "whole_body_weight_lift") weights_.lift = p.as_double();
            else if (name == "whole_body_weight_facing") weights_.facing = p.as_double();
            else if (name == "whole_body_weight_rest") weights_.rest = *restWeights(p);
            else if (name == "whole_body_candidates") max_candidates_ = static_cast<std::size_t>(p.as_int());
            else if (name == "whole_body_max_view_angle") max_view_angle_ = p.as_double();
            else if (name == "whole_body_view_frame") view_frame_ = p.as_string();
            else if (name == "whole_body_ik_solver") ik_solver_ = p.as_string();
            else if (name == "whole_body_weight_arm_joints") {
                const auto weights = p.as_double_array();
                std::copy(weights.begin(), weights.end(), weights_.arm.begin());
            }
        }
    }

    // Single-flight guard. An arm goal is refused only during whole-body motion, so
    // arm-on-arm behaviour is unchanged and this never refuses without a whole-body goal.
    MotionTicket beginArmMotion()
    {
        std::lock_guard<std::mutex> lock(motion_->mutex);
        if (motion_->whole_body_active) return nullptr;
        ++motion_->arm_active;
        return MotionTicket(motion_.get(), [motion = motion_](void *) {
            std::lock_guard<std::mutex> release(motion->mutex);
            --motion->arm_active;
        });
    }

    static std::string armRefusedStatus()
    {
        return "Refused: a whole-body motion is in progress";
    }

    // The start state of any goal. Under a fixed base this is the plain current state.
    void setStartToCurrent(const std::shared_ptr<MoveGroupInterface> & group)
    {
        group->setStartStateToCurrentState();
        if (base_mode_ == "fixed") return;
        clearVoxelsInsideRobot();
        const auto start = repairedStart(group->getName());
        if (!start.joint_state.name.empty()) group->setStartState(start);
    }

    // Plans and, unless plan_only, executes a whole-body goal.
    Outcome moveTo(
        const std::string & group_name, const std::string & frame_id, const geometry_msgs::msg::Pose & target,
        bool cartesian, bool plan_only, const CancelCheck & canceled)
    {
        const MotionTicket ticket = beginWholeBodyMotion();
        if (!ticket) return fail("Refused: another motion is in progress");

        std::string why;
        if (!passesGate(group_name, why)) return fail(why);
        const Entry & entry = entries_.at(group_name);

        if (cartesian) {
            // MoveIt returns code 1 with fraction 0 here, which reads as success.
            return fail("Cartesian paths are not supported on " + group_name + ": use " + entry.arm->getName());
        }
        if (!isFinite(target)) return fail("Target pose has a non-finite value");

        BasePose base;
        if (!currentBase(base, why)) return fail(why);

        geometry_msgs::msg::Pose goal;
        const std::string frame = frame_id.empty() ? "base_footprint" : frame_id;
        try {
            tf2::doTransform(target, goal, tf_buffer_->lookupTransform("map", frame, tf2::TimePointZero));
        } catch (const tf2::TransformException & ex) {
            return fail(std::string("Cannot freeze the goal in map: ") + ex.what());
        }

        clearVoxelsInsideRobot();
        applyPlanningParameters();
        const GoalSettings settings = goalSettings(entry);
        MoveGroupInterface::Plan plan;
        std::shared_ptr<MoveGroupInterface> runner;
        double travel = 0.0;

        // A group whose chain the solver cannot model keeps the sampled path, and so does a
        // goal that arrives before /joint_states has given every joint of the chain: the
        // solver would hold a missing joint, the lift among them, at its model default.
        bool full_body = settings.ik_solver == "full_body" && entry.chain;
        if (full_body) {
            const std::string unseen = entry.chain->unknown(currentWithBase(base));
            if (!unseen.empty()) {
                RCLCPP_WARN(
                    node_->get_logger(), "[%s] No position for %s on /joint_states yet: sampling base poses instead "
                    "of the full-body IK", group_name.c_str(), unseen.c_str());
                full_body = false;
            }
        }
        std::map<std::string, double> joints;
        if (solveForArmAlone(entry, goal, base, settings.rest, full_body, joints)) {
            setStartToCurrent(entry.arm);
            if (entry.arm->setJointValueTarget(joints) &&
                planRetryingInvalid(*entry.arm, plan, canceled) == moveit::core::MoveItErrorCode::SUCCESS) {
                runner = entry.arm;
            } else {
                RCLCPP_INFO(
                    node_->get_logger(), "[%s] No arm-only path to the IK solution: %s", group_name.c_str(),
                    full_body ? "solving for the whole body" : "sampling base poses");
            }
        }
        if (canceled()) return cancelResult();

        // Both base paths share one lookup, so a missing view frame is reported once.
        const auto view = runner ? std::nullopt : viewLimit(settings);
        if (!runner && full_body) {
            const Outcome planned =
                planWithFullBodyIk(entry, group_name, goal, base, settings, view, canceled, plan, travel);
            if (planned.canceled) return planned;
            if (planned.success) {
                runner = entry.body;
            } else {
                RCLCPP_INFO(
                    node_->get_logger(), "[%s] %s: sampling base poses", group_name.c_str(), planned.status.c_str());
            }
        }

        if (!runner) {
            Outcome planned =
                planWithSampledBase(entry, group_name, goal, base, settings, view, canceled, plan, travel);
            if (!planned.success) return planned;
            runner = entry.body;
        }

        const std::string note =
            runner == entry.arm ? " (base fixed)" : " (base travel " + std::to_string(travel) + " m)";
        if (plan_only) {
            std::lock_guard<std::mutex> lock(mutex_);
            stored_[group_name] = StoredPlan{plan, base, runner == entry.arm};
            return Outcome{true, false, "Plan Only" + note};
        }

        // Planning can take many seconds, and Nav2 or a joystick can take the base meanwhile.
        if (!passesGate(group_name, why)) return fail(why);
        if (baseMovedSince(base, why)) return fail(why);
        if (canceled()) return cancelResult();

        Outcome executed = execute(runner, plan, canceled, ticket);
        if (executed.success) {
            if (on_motion_success_) on_motion_success_();
            // Planned travel, so it only describes a motion that finished.
            executed.status += note;
        }
        return executed;
    }

    // Executes the plan a plan-only goal stored, if the base has not moved since.
    // MoveIt's own start check is one-sided for the planar joint, so this checks both sides.
    Outcome executeStored(const std::string & group_name)
    {
        StoredPlan stored;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            auto it = stored_.find(group_name);
            if (it == stored_.end()) {
                return fail("No stored plan for group '" + group_name + "'");
            }
            stored = it->second;
        }
        const MotionTicket ticket = beginWholeBodyMotion();
        if (!ticket) return fail("Refused: another motion is in progress (plan still stored)");
        std::string why;
        if (!passesGate(group_name, why)) return fail(why + " (plan still stored)");
        if (baseMovedSince(stored.base, why)) return fail(why + " (plan still stored)");
        const Entry & entry = entries_.at(group_name);
        Outcome executed =
            execute(stored.arm_only ? entry.arm : entry.body, stored.plan, [] { return false; }, ticket);
        if (executed.success) {
            {
                std::lock_guard<std::mutex> lock(mutex_);
                stored_.erase(group_name);
            }
            if (on_motion_success_) on_motion_success_();
        }
        return executed;
    }

private:
    struct Entry
    {
        std::shared_ptr<MoveGroupInterface> body;  // whole_body_*: base, lift, arm
        std::shared_ptr<MoveGroupInterface> arm;   // *_arm_lift: base stays still
        std::string tip;
        std::string shoulder;
        std::string idle_arm;              // the other arm's group, which this goal never moves
        std::set<std::string> idle_links;  // links that move with the other arm's joints
        std::string lift_held;             // this arm's group without the lift, for IK at the current height
        // The whole-body group's kinematics for whole_body_ik_solver full_body. Null when the
        // solver cannot model the group, which then keeps the sampled path. Used by one goal
        // at a time, because it keeps the state it computes with.
        std::shared_ptr<dls_ik::MoveItChain> chain;
    };

    // The parameters one goal uses, read once so that a change during the goal cannot
    // mix two settings.
    struct GoalSettings
    {
        whole_body_goal::Weights weights;
        std::string rest_state;
        whole_body_goal::Joints rest;  // IK seed and preferred arm posture, without the lift
        std::size_t max_candidates;
        double max_view_angle;  // pi when off
        std::string view_frame;
        std::string ik_solver;  // full_body or sampled
    };

    // The per-joint weights of whole_body_weight_rest, which holds one weight for every arm
    // joint or one per joint. Nothing when the value is neither, or a weight is negative.
    static std::optional<std::array<double, whole_body_goal::kArmJoints>> restWeights(const rclcpp::Parameter & p)
    {
        std::vector<double> values;
        if (p.get_type() == rclcpp::ParameterType::PARAMETER_DOUBLE) {
            values.assign(whole_body_goal::kArmJoints, p.as_double());
        } else if (p.get_type() == rclcpp::ParameterType::PARAMETER_DOUBLE_ARRAY) {
            values = p.as_double_array();
        }
        if (values.size() != whole_body_goal::kArmJoints ||
            !std::all_of(values.begin(), values.end(), [](double w) { return std::isfinite(w) && w >= 0.0; })) {
            return std::nullopt;
        }
        std::array<double, whole_body_goal::kArmJoints> weights{};
        std::copy(values.begin(), values.end(), weights.begin());
        return weights;
    }

    GoalSettings goalSettings(const Entry & entry)
    {
        GoalSettings settings;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            settings.weights = weights_;
            settings.rest_state = rest_state_;
            settings.max_candidates = max_candidates_;
            settings.max_view_angle = max_view_angle_;
            settings.view_frame = view_frame_;
            settings.ik_solver = ik_solver_;
        }
        // The lift stays out: it is the slowest joint, so a goal near its current height
        // arrives soonest, and its weight is on its own motion.
        model_->getJointModelGroup(entry.arm->getName())
            ->getVariableDefaultPositions(settings.rest_state, settings.rest);
        settings.rest.erase("lift_joint");
        return settings;
    }

    struct StoredPlan
    {
        MoveGroupInterface::Plan plan;
        BasePose base;
        bool arm_only;
    };

    using Gid = std::array<uint8_t, RMW_GID_STORAGE_SIZE>;
    using Uuid = std::array<uint8_t, 16>;
    using GetResultService = FollowJointTrajectory::Impl::GetResultService;

    struct Nav2Status
    {
        bool active{false};
        Gid server{};  // the publisher of the status
    };

    // Shared with tickets and execution threads, which can outlive this object at shutdown.
    struct MotionState
    {
        std::mutex mutex;
        bool whole_body_active{false};
        int arm_active{0};
        int executing{0};  // whole-body executions move_group has not finished
    };

    MotionTicket beginWholeBodyMotion()
    {
        std::lock_guard<std::mutex> lock(motion_->mutex);
        if (motion_->whole_body_active || motion_->arm_active > 0) return nullptr;
        motion_->whole_body_active = true;
        return MotionTicket(motion_.get(), [motion = motion_](void *) {
            std::lock_guard<std::mutex> release(motion->mutex);
            motion->whole_body_active = false;
        });
    }

    // The controllers a whole-body plan can use, as named in moveit_controllers.yaml, each
    // with a joint that only it moves.
    static const std::vector<std::pair<std::string, std::string>> & controllerJoints()
    {
        static const std::vector<std::pair<std::string, std::string>> joints = {
            {"base_controller", "virtual_joint"},
            {"left_joint_trajectory_controller", "openarm_left_joint1"},
            {"right_joint_trajectory_controller", "openarm_right_joint1"},
            {"lift_controller", "lift_joint"}};
        return joints;
    }

    static std::set<std::string> controllersOf(const MoveGroupInterface::Plan & plan)
    {
        std::set<std::string> joints(
            plan.trajectory.joint_trajectory.joint_names.begin(), plan.trajectory.joint_trajectory.joint_names.end());
        joints.insert(
            plan.trajectory.multi_dof_joint_trajectory.joint_names.begin(),
            plan.trajectory.multi_dof_joint_trajectory.joint_names.end());
        std::set<std::string> controllers;
        for (const auto & [controller, joint] : controllerJoints()) {
            if (joints.count(joint) > 0) controllers.insert(controller);
        }
        return controllers;
    }

    static Outcome fail(const std::string & status)
    {
        return Outcome{false, false, status};
    }

    static Outcome cancelResult()
    {
        return Outcome{false, true, "Canceled"};
    }

    static bool isFinite(const geometry_msgs::msg::Pose & p)
    {
        return std::isfinite(p.position.x) && std::isfinite(p.position.y) && std::isfinite(p.position.z) &&
               std::isfinite(p.orientation.x) && std::isfinite(p.orientation.y) &&
               std::isfinite(p.orientation.z) && std::isfinite(p.orientation.w);
    }

    // Plans, and plans again while MoveIt's final validation rejects the plan
    // (INVALID_MOTION_PLAN), up to kInvalidPlanRetries times. Such a plan shows that a path
    // exists, so another try with the same goal and base box usually passes, where giving up
    // moves on to another base pose or widens the base box.
    moveit::core::MoveItErrorCode planRetryingInvalid(
        MoveGroupInterface & group, MoveGroupInterface::Plan & plan, const CancelCheck & canceled)
    {
        auto code = group.plan(plan);
        for (int retry = 1; retry <= kInvalidPlanRetries &&
                            code == moveit::core::MoveItErrorCode::INVALID_MOTION_PLAN && !canceled();
             ++retry) {
            RCLCPP_INFO(
                node_->get_logger(), "[%s] Plan failed validation: planning again (%d of %d)",
                group.getName().c_str(), retry, kInvalidPlanRetries);
            code = group.plan(plan);
        }
        return code;
    }

    void applyPlanningParameters()
    {
        // Read before taking the lock: the parameter callback holds the node's
        // parameter lock while it waits for mutex_ in applyParameters().
        const double arm_velocity = node_->get_parameter("max_velocity_scaling_factor").as_double();
        const double arm_acceleration = node_->get_parameter("max_acceleration_scaling_factor").as_double();
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto & [name, entry] : entries_) {
            (void)name;
            entry.body->setPlannerId(planner_id_);
            entry.body->setPlanningTime(planning_time_);
            entry.body->setNumPlanningAttempts(kPlanningAttempts);
            entry.body->setMaxVelocityScalingFactor(velocity_scaling_);
            entry.body->setMaxAccelerationScalingFactor(acceleration_scaling_);
            entry.body->setGoalJointTolerance(goal_joint_tolerance_);
            entry.arm->setPlannerId(planner_id_);
            entry.arm->setPlanningTime(planning_time_);
            entry.arm->setNumPlanningAttempts(kPlanningAttempts);
            // A goal the arm can reach alone moves at the speed of any other arm goal.
            entry.arm->setMaxVelocityScalingFactor(arm_velocity);
            entry.arm->setMaxAccelerationScalingFactor(arm_acceleration);
            entry.arm->setGoalJointTolerance(goal_joint_tolerance_);
        }
    }

    // Runs on every whole-body request. Each check names what a caller has to fix.
    bool passesGate(const std::string & group_name, std::string & why)
    {
        if (base_mode_ != "whole_body") {
            why = "Whole-body mode unavailable: this bring-up runs base_mode:=" + base_mode_;
            return false;
        }
        if (entries_.find(group_name) == entries_.end()) {
            why = "Whole-body mode unavailable: this commander's robot model has no base variables in " + group_name;
            return false;
        }
        if (!sceneAllowsWholeBody(why)) return false;
        BasePose first;
        if (!currentBase(first, why)) return false;
        if (!base_server_->wait_for_action_server(std::chrono::seconds(1))) {
            why = "No base server on /base_controller/follow_joint_trajectory: is the base follower running?";
            return false;
        }
        const std::string nav2_action = nav2ActiveAction();
        if (!nav2_action.empty()) {
            why = "Nav2 has an active goal on " + nav2_action + ": the base is in use";
            return false;
        }
        // Two TF samples: the commander has no other view of base speed that also
        // covers the map to odom correction. The window is on the node's clock, because
        // a loaded machine runs the simulation at a fraction of real time and /clock can
        // stall for longer than a fixed sleep. A tiny interval would also inflate the speed.
        const rclcpp::Time first_time = node_->now();
        const auto give_up = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        double interval = 0.0;
        while (interval < 0.25 && std::chrono::steady_clock::now() < give_up) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            interval = (node_->now() - first_time).seconds();
        }
        if (interval <= 0.0) {
            why = "The node's clock is not advancing: is the simulation running?";
            return false;
        }
        BasePose second;
        if (!currentBase(second, why)) return false;
        const double speed = std::hypot(second[0] - first[0], second[1] - first[1]) / interval;
        const double turn_rate = std::abs(std::remainder(second[2] - first[2], 2.0 * M_PI)) / interval;
        if (speed > 0.03 || turn_rate > 0.05) {
            why = "The base is moving (" + std::to_string(speed) + " m/s, " + std::to_string(turn_rate) +
                  " rad/s): wait until it is at rest";
            return false;
        }
        return true;
    }

    // The Nav2 action with an active goal, or an empty string. A server that dies during a
    // goal never reports its end, and its last status stays here. A restarted server
    // publishes no status until its first goal, so a publisher on the topic proves nothing
    // either: a status counts only while the server that sent it is still in the graph.
    std::string nav2ActiveAction()
    {
        std::vector<std::pair<std::string, Gid>> active;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            for (const auto & [action, status] : nav2_status_) {
                if (status.active) active.emplace_back(action, status.server);
            }
        }
        for (const auto & [action, server] : active) {
            for (const auto & endpoint : node_->get_publishers_info_by_topic("/" + action + "/_action/status")) {
                if (endpoint.endpoint_gid() == server) return action;
            }
        }
        return "";
    }

    // A plan starts from the base pose it was planned at. The base follower refuses a
    // far start, but an arm-only plan never asks it, and would end in the wrong place in map.
    bool baseMovedSince(const BasePose & planned, std::string & why)
    {
        BasePose base;
        if (!currentBase(base, why)) return true;
        const double moved = std::hypot(base[0] - planned[0], base[1] - planned[1]);
        const double turned = std::abs(std::remainder(base[2] - planned[2], 2.0 * M_PI));
        if (moved <= 0.05 && turned <= 0.05) return false;
        why = "Base moved " + std::to_string(moved) + " m, " + std::to_string(turned) +
              " rad since the plan: plan again";
        return true;
    }

    // Asks move_group, because it can run another SRDF than this commander. This
    // must never request the OCTOMAP component: reading it races the updater and
    // has crashed move_group.
    bool sceneAllowsWholeBody(std::string & why)
    {
        if (!get_planning_scene_->service_is_ready()) {
            why = "Planning scene service not available: is move_group up?";
            return false;
        }
        auto request = std::make_shared<moveit_msgs::srv::GetPlanningScene::Request>();
        request->components.components = moveit_msgs::msg::PlanningSceneComponents::ROBOT_STATE |
                                         moveit_msgs::msg::PlanningSceneComponents::ALLOWED_COLLISION_MATRIX;
        auto future = get_planning_scene_->async_send_request(request);
        if (future.wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
            why = "Timed out asking move_group for its planning scene";
            return false;
        }
        const auto response = future.get();
        const auto & names = response->scene.robot_state.multi_dof_joint_state.joint_names;
        if (std::find(names.begin(), names.end(), "virtual_joint") == names.end()) {
            why = "move_group's robot model has no base joint: start it with base_mode:=whole_body";
            return false;
        }
        // Turning all checking off also allows <octomap>, so base_link is the one to report first.
        // The octomap check reads the pair itself, as MoveIt does, so an entry of the pair's
        // own counts as well as the default entries.
        const auto & acm = response->scene.allowed_collision_matrix;
        if (collision_matrix_edit::defaultAllows(acm, "base_link")) {
            why = "Collision checking is off: call toggle_all_collision_checking first";
            return false;
        }
        if (collision_matrix_edit::allows(acm, "base_link", "<octomap>")) {
            why = "Octomap collision checking is off: call toggle_octomap_collision first";
            return false;
        }
        return true;
    }

    bool currentBase(BasePose & base, std::string & why)
    {
        // The TF buffer can still be empty just after a start.
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (!tf_buffer_->canTransform("map", "base_footprint", tf2::TimePointZero) &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        try {
            const auto t = tf_buffer_->lookupTransform("map", "base_footprint", tf2::TimePointZero);
            tf2::Quaternion q;
            tf2::fromMsg(t.transform.rotation, q);
            base = {t.transform.translation.x, t.transform.translation.y, tf2::getYaw(q)};
            return true;
        } catch (const tf2::TransformException & ex) {
            why = std::string("No base pose in map: ") + ex.what();
            return false;
        }
    }

    static moveit_msgs::msg::RobotState baseState(const BasePose & base)
    {
        moveit_msgs::msg::RobotState state;
        state.is_diff = true;
        state.multi_dof_joint_state.header.frame_id = "map";
        state.multi_dof_joint_state.joint_names = {"virtual_joint"};
        geometry_msgs::msg::Transform t;
        t.translation.x = base[0];
        t.translation.y = base[1];
        t.rotation.z = std::sin(base[2] / 2.0);
        t.rotation.w = std::cos(base[2] / 2.0);
        state.multi_dof_joint_state.transforms = {t};
        return state;
    }

    // IK on `group`, the arm and lift group or the arm's own, with the base held at the
    // given pose. Fills `joints` with the arm and the lift of the solution. Joints that are
    // not in the seed start from the current state, and a lift outside `group` stays there.
    bool solveAtBase(
        const Entry & entry, const std::string & group, const geometry_msgs::msg::Pose & target_in_map,
        const BasePose & base, std::map<std::string, double> & joints, const std::map<std::string, double> & seed)
    {
        auto request = std::make_shared<moveit_msgs::srv::GetPositionIK::Request>();
        request->ik_request.group_name = group;
        request->ik_request.robot_state = baseState(base);
        for (const auto & [name, value] : seed) {
            request->ik_request.robot_state.joint_state.name.push_back(name);
            request->ik_request.robot_state.joint_state.position.push_back(value);
        }
        request->ik_request.avoid_collisions = true;
        request->ik_request.ik_link_name = entry.tip;
        request->ik_request.pose_stamped.header.frame_id = "map";
        request->ik_request.pose_stamped.pose = target_in_map;
        auto future = compute_ik_->async_send_request(request);
        if (future.wait_for(std::chrono::seconds(5)) != std::future_status::ready) return false;
        const auto response = future.get();
        if (response->error_code.val != moveit_msgs::msg::MoveItErrorCodes::SUCCESS) return false;
        const auto & active = entry.arm->getActiveJoints();
        joints.clear();
        const auto & state = response->solution.joint_state;
        for (size_t i = 0; i < state.name.size(); ++i) {
            if (std::find(active.begin(), active.end(), state.name[i]) != active.end()) {
                joints[state.name[i]] = state.position[i];
            }
        }
        return joints.size() == active.size();
    }

    // A joint solution for the arm and lift with the base where it is. Moving the base for a
    // goal the arm can reach is the one thing this first attempt exists to prevent, so it
    // tries several solvers and seeds before it gives up.
    //
    // It tries the lift held at its height and the lift free, in the order
    // whole_body_goal::holdLiftFirst gives for the goal's height. With dls, which
    // whole_body_ik_solver full_body sets, each lift mode first runs the solver of
    // planWithFullBodyIk with the base held, once from the current posture and once from
    // the rest state; it is deterministic, so one run per seed is enough. TRAC-IK follows
    // in every case, because the DLS keeps the arm kLimitMargin inside its stops and some
    // goals the arm reaches need a joint on a stop: a hand close in front and pointing
    // forward puts joint3 and joint5 at pi/2. One TRAC-IK answer says little: each call
    // gets about 50 ms, and its solution can miss the clearance check from one seed and
    // pass it from another. So it runs a few times.
    //
    // A lift that stopped just past its limit would carry into those solutions and fail
    // setJointValueTarget. So they solve with the lift at the limit, where the plan starts.
    bool solveForArmAlone(
        const Entry & entry, const geometry_msgs::msg::Pose & goal, const BasePose & base,
        const std::map<std::string, double> & rest, bool dls, std::map<std::string, double> & joints)
    {
        const std::map<std::string, double> current_state;
        std::map<std::string, double> held_current;
        const auto lift_at_limit = startAtJointLimits({"lift_joint"}).joint_state;
        for (size_t i = 0; i < lift_at_limit.name.size(); ++i) {
            held_current[lift_at_limit.name[i]] = lift_at_limit.position[i];
        }
        std::map<std::string, double> held_rest = rest;
        held_rest.insert(held_current.begin(), held_current.end());

        // The variables the DLS frees, and the group and seeds of the TRAC-IK calls.
        struct LiftMode
        {
            dls_ik::Free free;
            const std::string & group;
            std::vector<const std::map<std::string, double> *> seeds;
        };
        const LiftMode lift_held{dls_ik::Free::Arm, entry.lift_held, {&held_current, &held_rest}};
        const LiftMode lift_free{
            dls_ik::Free::ArmAndLift, entry.arm->getName(), {&current_state, &rest, &current_state, &rest}};
        std::optional<double> hand_z;
        try {
            hand_z = tf_buffer_->lookupTransform("map", entry.tip, tf2::TimePointZero).transform.translation.z;
        } catch (const tf2::TransformException & ex) {
            RCLCPP_WARN(node_->get_logger(), "Arm-only IK frees the lift first: %s", ex.what());
        }
        const bool hold_first = whole_body_goal::holdLiftFirst(goal.position.z, hand_z);

        const auto current = currentWithBase(base);
        auto at_rest = current;
        for (const auto & [name, value] : rest) at_rest[name] = value;
        const Eigen::Isometry3d target = toIsometry(goal);
        int dls_runs = 0;
        int dls_reached = 0;
        int dls_on_limit = 0;
        const auto byDls = [&](dls_ik::Free free) {
            auto & chain = *entry.chain;
            const auto limits = chain.joints(current, rest, free);
            for (const std::map<std::string, double> * seed : {&current, &std::as_const(at_rest)}) {
                ++dls_runs;
                const auto result = dls_ik::solve(chain.function(), limits, chain.vector(*seed), target);
                if (!result.reached) continue;
                ++dls_reached;
                joints = armJoints(entry, chain.named(result.q));
                if (nearJointLimit(joints)) {
                    ++dls_on_limit;
                    continue;
                }
                if (goalHasClearance(base, joints)) return true;
            }
            return false;
        };
        int calls = 0;
        int solved = 0;
        const auto byTracIk = [&](const LiftMode & mode) {
            for (const auto * seed : mode.seeds) {
                ++calls;
                if (!solveAtBase(entry, mode.group, goal, base, joints, *seed)) continue;
                ++solved;
                if (goalHasClearance(base, joints)) return true;
            }
            return false;
        };

        for (const LiftMode * mode : {hold_first ? &lift_held : &lift_free, hold_first ? &lift_free : &lift_held}) {
            if (dls && byDls(mode->free)) return true;
            if (byTracIk(*mode)) return true;
        }
        std::string dls_text;
        if (dls) {
            dls_text = std::to_string(dls_reached) + " of " + std::to_string(dls_runs) +
                       " DLS solves reached the goal, " + std::to_string(dls_on_limit) + " of those on a joint limit; ";
        }
        RCLCPP_INFO(
            node_->get_logger(), "[%s] No usable arm-only solution (%s%d of %d TRAC-IK calls solved; none with "
            "clearance, lift %s first): %s", entry.arm->getName().c_str(), dls_text.c_str(), solved, calls,
            hold_first ? "held" : "free", dls ? "solving for the whole body" : "sampling base poses");
        return false;
    }

    // The robot cannot stand inside an obstacle, so octomap contact at the current state
    // proves those voxels are wrong. A stale voxel behind the robot's own surface gets no
    // ray through it, so it stays, and every plan fails its start check until it goes.
    // MoveIt has no way to edit part of the octree, so this clears all of it. What is out
    // of the camera's view at this moment is forgotten and plans as free space.
    void clearVoxelsInsideRobot()
    {
        auto request = std::make_shared<moveit_msgs::srv::GetStateValidity::Request>();
        request->robot_state.is_diff = true;
        auto future = state_validity_->async_send_request(request);
        if (future.wait_for(std::chrono::seconds(2)) != std::future_status::ready) return;
        const auto response = future.get();
        std::string links;
        for (const auto & contact : response->contacts) {
            if (contact.contact_body_1 == "<octomap>") links += " " + contact.contact_body_2;
            else if (contact.contact_body_2 == "<octomap>") links += " " + contact.contact_body_1;
        }
        if (links.empty()) return;
        RCLCPP_WARN(node_->get_logger(), "Clearing the octomap: the current state touches voxels at%s", links.c_str());
        auto cleared = clear_octomap_->async_send_request(std::make_shared<std_srvs::srv::Empty::Request>());
        if (cleared.wait_for(std::chrono::seconds(2)) != std::future_status::ready) return;
        // The camera publishes at about 5 Hz of the node's clock, so a second on that clock
        // lets the updater put back what the camera sees. A simulator below real time
        // stretches that second; the wall bound catches a clock that has stopped.
        const rclcpp::Time cleared_at = node_->now();
        const auto give_up = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while ((node_->now() - cleared_at).seconds() < 1.0 && std::chrono::steady_clock::now() < give_up) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
    }

    // A position controller can stop just past a joint limit, and from there every plan
    // fails with "Start state out of bounds" until something moves that joint. MoveIt's
    // fix_start_state does not help: it only normalizes continuous and planar joints. So
    // a joint slightly past its limit starts from the limit. A joint farther out than
    // this is left alone, and MoveIt reports it, because that is a real fault. MoveIt
    // checks the bounds of the planned group only, so other joints keep their real value.
    moveit_msgs::msg::RobotState startAtJointLimits(const std::vector<std::string> & variables)
    {
        const double tolerance = 0.02;
        moveit_msgs::msg::RobotState start;
        start.is_diff = true;
        std::lock_guard<std::mutex> lock(mutex_);
        for (const auto & name : variables) {
            const auto known = joint_positions_.find(name);
            if (known == joint_positions_.end()) continue;
            const double value = known->second;
            const auto & bounds = model_->getVariableBounds(name);
            if (!bounds.position_bounded_) continue;
            const double limit = std::clamp(value, bounds.min_position_, bounds.max_position_);
            if (limit != value && std::abs(limit - value) <= tolerance) {
                start.joint_state.name.push_back(name);
                start.joint_state.position.push_back(limit);
            }
        }
        return start;
    }

    // A goal with little clearance can settle into contact with the robot itself, and
    // from there every plan fails CheckStartStateCollision. MoveIt no longer has an
    // adapter that repairs a start state in collision, so a start a little higher stands
    // in for the current state, and the controller closes the difference when the
    // trajectory begins. allowed_start_tolerance in move_group.yaml accepts these raises.
    // Contact that they do not clear is left for MoveIt to report, because that is a
    // real collision.
    void raiseLiftOutOfSelfContact(moveit_msgs::msg::RobotState & start)
    {
        if (stateValid(start)) return;
        auto & names = start.joint_state.name;
        auto & positions = start.joint_state.position;
        const auto listed = std::find(names.begin(), names.end(), "lift_joint");
        double lift;
        if (listed != names.end()) {
            lift = positions[static_cast<size_t>(listed - names.begin())];
        } else {
            std::lock_guard<std::mutex> lock(mutex_);
            const auto known = joint_positions_.find("lift_joint");
            if (known == joint_positions_.end()) return;
            lift = known->second;
        }
        const double highest = model_->getVariableBounds("lift_joint").max_position_;
        for (const double raise : {0.002, 0.005, 0.01, 0.02}) {
            if (lift + raise > highest) return;
            auto candidate = start;
            const auto at = std::find(candidate.joint_state.name.begin(), candidate.joint_state.name.end(), "lift_joint");
            if (at != candidate.joint_state.name.end()) {
                candidate.joint_state.position[static_cast<size_t>(at - candidate.joint_state.name.begin())] = lift + raise;
            } else {
                candidate.joint_state.name.push_back("lift_joint");
                candidate.joint_state.position.push_back(lift + raise);
            }
            if (stateValid(candidate)) {
                RCLCPP_WARN(
                    node_->get_logger(), "The current state is in contact: planning from the lift %.0f mm higher",
                    raise * 1000.0);
                start = candidate;
                return;
            }
        }
    }

    // The current state with the small repairs a plan needs to be able to start from it.
    // Each repair changes only joints of the planned group: the trajectory commands those
    // joints alone, so a change to any other joint would plan for a robot that is not there.
    // A group without the lift therefore gets no raise, and MoveIt reports the contact.
    moveit_msgs::msg::RobotState repairedStart(const std::string & group_name)
    {
        if (!model_->hasJointModelGroup(group_name)) return moveit_msgs::msg::RobotState();
        const auto & variables = model_->getJointModelGroup(group_name)->getVariableNames();
        auto start = startAtJointLimits(variables);
        if (std::find(variables.begin(), variables.end(), "lift_joint") != variables.end()) {
            raiseLiftOutOfSelfContact(start);
        }
        return start;
    }

    // The lift is exempt: its top stop is a normal pose, where the home state stands, and
    // goals near shoulder height often need it.
    bool nearJointLimit(const std::map<std::string, double> & joints) const
    {
        const double margin = 0.01;
        for (const auto & [name, value] : joints) {
            if (name == "lift_joint") continue;
            const auto & bounds = model_->getVariableBounds(name);
            if (bounds.position_bounded_ &&
                (value < bounds.min_position_ + margin || value > bounds.max_position_ - margin)) {
                return true;
            }
        }
        return false;
    }

    // No group name, so this checks the whole robot: compute_ik only checks the links of
    // its group, and the idle arm can reach the base when the lift is low.
    // If given, contacts receives the names of the bodies in contact (links, scene objects,
    // or "<octomap>") when the state is invalid.
    bool stateValid(const moveit_msgs::msg::RobotState & state, std::set<std::string> * contacts = nullptr)
    {
        auto request = std::make_shared<moveit_msgs::srv::GetStateValidity::Request>();
        request->robot_state = state;
        auto future = state_validity_->async_send_request(request);
        if (future.wait_for(std::chrono::seconds(2)) != std::future_status::ready) return false;
        const auto response = future.get();
        if (contacts) {
            for (const auto & contact : response->contacts) {
                contacts->insert(contact.contact_body_1);
                contacts->insert(contact.contact_body_2);
            }
        }
        return response->valid;
    }

    bool stateValidAtBase(
        const BasePose & base, const std::map<std::string, double> & joints,
        std::set<std::string> * contacts = nullptr)
    {
        auto state = baseState(base);
        for (const auto & [name, value] : joints) {
            state.joint_state.name.push_back(name);
            state.joint_state.position.push_back(value);
        }
        return stateValid(state, contacts);
    }

    // The lift settles below its command (about 3 mm in MuJoCo), so a goal also has to be
    // valid somewhat below where it asks the lift to stop.
    bool goalHasClearance(
        const BasePose & base, std::map<std::string, double> joints, std::set<std::string> * contacts = nullptr)
    {
        if (!stateValidAtBase(base, joints, contacts)) return false;
        const auto lift = joints.find("lift_joint");
        if (lift == joints.end()) return true;
        const double margin = 0.01;
        lift->second = std::max(lift->second - margin, model_->getVariableBounds("lift_joint").min_position_);
        return stateValidAtBase(base, joints, contacts);
    }

    static bool touchesIdleArm(const Entry & entry, const std::set<std::string> & contacts)
    {
        return std::any_of(contacts.begin(), contacts.end(), [&](const std::string & body) {
            return entry.idle_links.count(body) > 0;
        });
    }

    // The limit of whole_body_max_view_angle at the view frame's position, or nothing when
    // the limit is off or the frame has no transform.
    std::optional<whole_body_goal::ViewLimit> viewLimit(const GoalSettings & settings)
    {
        if (settings.max_view_angle >= M_PI) return std::nullopt;
        try {
            const auto t = tf_buffer_->lookupTransform("base_footprint", settings.view_frame, tf2::TimePointZero);
            return whole_body_goal::ViewLimit{
                {t.transform.translation.x, t.transform.translation.y}, settings.max_view_angle};
        } catch (const tf2::TransformException & ex) {
            RCLCPP_WARN(
                node_->get_logger(), "Planning without whole_body_max_view_angle: %s", ex.what());
            return std::nullopt;
        }
    }

    std::vector<whole_body_goal::BaseSample> sampleBasePoses(
        const Entry & entry, const geometry_msgs::msg::Pose & goal, const BasePose & base,
        const whole_body_goal::Weights & weights, const std::optional<whole_body_goal::ViewLimit> & view)
    {
        tf2::Quaternion q;
        tf2::fromMsg(goal.orientation, q);
        const tf2::Vector3 hand_z = tf2::quatRotate(q, tf2::Vector3(0.0, 0.0, 1.0));
        double shoulder_x = 0.0;
        double shoulder_y = 0.0;
        try {
            const auto t = tf_buffer_->lookupTransform("base_footprint", entry.shoulder, tf2::TimePointZero);
            shoulder_x = t.transform.translation.x;
            shoulder_y = t.transform.translation.y;
        } catch (const tf2::TransformException & ex) {
            RCLCPP_WARN(node_->get_logger(), "Sampling around the base centre: %s", ex.what());
        }
        return whole_body_goal::sampleBasePoses(
            goal.position.x, goal.position.y, hand_z.x(), hand_z.y(), base, shoulder_x, shoulder_y, weights, rng_,
            view);
    }

    std::map<std::string, double> currentJoints()
    {
        std::lock_guard<std::mutex> lock(mutex_);
        return joint_positions_;
    }

    // currentJoints with the base at `base`, as the solver's chain names it.
    std::map<std::string, double> currentWithBase(const BasePose & base)
    {
        auto current = currentJoints();
        current["virtual_joint/x"] = base[0];
        current["virtual_joint/y"] = base[1];
        current["virtual_joint/theta"] = base[2];
        return current;
    }

    static Eigen::Isometry3d toIsometry(const geometry_msgs::msg::Pose & pose)
    {
        const Eigen::Quaterniond q =
            Eigen::Quaterniond(pose.orientation.w, pose.orientation.x, pose.orientation.y, pose.orientation.z)
                .normalized();
        Eigen::Isometry3d t = Eigen::Isometry3d::Identity();
        t.translation() = Eigen::Vector3d(pose.position.x, pose.position.y, pose.position.z);
        t.linear() = q.toRotationMatrix();
        return t;
    }

    // The arm and the lift of a solver solution, the joints of the *_arm_lift group.
    static std::map<std::string, double> armJoints(const Entry & entry, const std::map<std::string, double> & values)
    {
        std::map<std::string, double> joints;
        for (const auto & name : entry.arm->getActiveJoints()) {
            const auto known = values.find(name);
            if (known != values.end()) joints[name] = known->second;
        }
        return joints;
    }

    // How one plan of the whole-body group to a goal state ended.
    struct BasePlan
    {
        bool success{false};
        bool out_of_bounds{false};  // setJointValueTarget refused the goal state
        int code{0};                // MoveIt's code when no plan was found
        std::string spin;           // why a plan that turned the base too far was dropped
    };

    // Plans the whole-body group from the current state, with the base at `base`, to the
    // arm and lift `joints` with the base at `sample`. Sets `travel` on success.
    BasePlan planToBase(
        const Entry & entry, const BasePose & base, const BasePose & sample, std::map<std::string, double> joints,
        double planning_time, const CancelCheck & canceled, MoveGroupInterface::Plan & plan, double & travel)
    {
        BasePlan result;
        joints["virtual_joint/x"] = sample[0];
        joints["virtual_joint/y"] = sample[1];
        joints["virtual_joint/theta"] = sample[2];
        // By-name start: the current-state message fails to plan in part of the heading range.
        moveit_msgs::msg::RobotState start = repairedStart(entry.body->getName());
        start.joint_state.name.insert(
            start.joint_state.name.end(), {"virtual_joint/x", "virtual_joint/y", "virtual_joint/theta"});
        start.joint_state.position.insert(start.joint_state.position.end(), {base[0], base[1], base[2]});
        entry.body->setStartState(start);
        if (!entry.body->setJointValueTarget(joints)) {
            result.out_of_bounds = true;
            return result;
        }
        // RRTConnect samples the base uniformly in this box, and path simplification
        // does not always remove a waypoint far off the straight line. A 5 m box gave
        // 2.18 m of travel for a 1.02 m displacement, through space the camera may not
        // have seen. So the small box around the straight line comes first, and the
        // large one only finds a way around an obstacle. A plan that failed validation
        // did find a path in the small box, so it does not widen the box: in the
        // planning benchmark, that widening caused every base path more than 0.25 m
        // off the straight line.
        const auto plan_in_box = [&](double margin, double seconds) {
            entry.body->setPlanningTime(seconds);
            entry.body->setWorkspace(
                std::min(base[0], sample[0]) - margin, std::min(base[1], sample[1]) - margin, -1.0,
                std::max(base[0], sample[0]) + margin, std::max(base[1], sample[1]) + margin, 3.0);
            return planRetryingInvalid(*entry.body, plan, canceled);
        };
        auto code = plan_in_box(0.3, std::min(2.0, planning_time));
        if (code != moveit::core::MoveItErrorCode::SUCCESS &&
            code != moveit::core::MoveItErrorCode::INVALID_MOTION_PLAN && !canceled()) {
            code = plan_in_box(5.0, planning_time);
        }
        if (code != moveit::core::MoveItErrorCode::SUCCESS) {
            result.code = code.val;
            return result;
        }
        const double turned = totalTurn(plan);
        const double heading_change = std::abs(std::remainder(sample[2] - base[2], 2.0 * M_PI));
        // The UnwrapPlanarHeading adapter in move_group keeps a plan from taking
        // the long way round across +-pi. This catches a pipeline that runs
        // without it, or a plan that really does spin. Smaller wiggles around
        // obstacles are normal, hence the margin of pi.
        if (turned > heading_change + M_PI) {
            result.spin = " Last plan spun " + std::to_string(turned) + " rad for a heading change of " +
                          std::to_string(heading_change) + " rad.";
            return result;
        }
        travel = basePathLength(plan);
        result.success = true;
        return result;
    }

    // The full-body goal of whole_body_ik_solver full_body, after the report's IK: one
    // joint state from dls_ik::solve() with the base, the lift and the arm free, the base's
    // position and the lift held near where they stand, its heading drawn toward the target
    // (whole_body_goal::headingToward), and the arm drawn toward the rest state, all in the
    // null space of the hand task. The heading follows the target because the head camera's
    // axis keeps the base's heading, and a goal that leaves the target out of view is not
    // planned to. The whole-body group plans to it as it plans to a sampled base pose. The
    // solve runs from the current posture, then from the rest state
    // unless that ends in the same state. A solution that misses the goal, ends on a joint
    // limit, lacks clearance or leaves the target out of the camera's view is not planned
    // to, and the failure's status says why, for moveTo to log before it falls back.
    Outcome planWithFullBodyIk(
        const Entry & entry, const std::string & group_name, const geometry_msgs::msg::Pose & goal,
        const BasePose & base, const GoalSettings & settings, const std::optional<whole_body_goal::ViewLimit> & view,
        const CancelCheck & canceled, MoveGroupInterface::Plan & plan, double & travel)
    {
        auto & chain = *entry.chain;
        const auto current = currentWithBase(base);
        auto at_rest = current;
        for (const auto & [name, value] : settings.rest) at_rest[name] = value;
        const auto limits = chain.joints(
            current, settings.rest, dls_ik::Free::WholeBody,
            whole_body_goal::headingToward(base, {goal.position.x, goal.position.y}));
        const Eigen::Isometry3d target = toIsometry(goal);
        double planning_time;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            planning_time = planning_time_;
        }
        std::vector<Eigen::VectorXd> tried;
        std::string reasons;
        const std::array<std::pair<const char *, const std::map<std::string, double> *>, 2> seeds = {{
            {"the current posture", &current},
            {"the rest state", &at_rest},
        }};
        for (const auto & [seed_name, seed] : seeds) {
            if (canceled()) return cancelResult();
            const auto result = dls_ik::solve(chain.function(), limits, chain.vector(*seed), target);
            if (std::any_of(tried.begin(), tried.end(), [&](const auto & q) {
                    return dls_ik::sameSolution(limits, q, result.q, 1e-3);
                })) {
                continue;
            }
            tried.push_back(result.q);
            const auto values = chain.named(result.q);
            const BasePose sample{values.at("virtual_joint/x"), values.at("virtual_joint/y"),
                                  values.at("virtual_joint/theta")};
            const auto joints = armJoints(entry, values);
            double from_rest = 0.0;
            for (const auto & [name, value] : settings.rest) {
                const auto at = joints.find(name);
                if (at != joints.end()) from_rest += std::abs(at->second - value);
            }
            const auto lift = joints.find("lift_joint");
            const auto lift_now = current.find("lift_joint");
            const double lift_moved = lift != joints.end() && lift_now != current.end()
                                          ? std::abs(lift->second - lift_now->second)
                                          : 0.0;
            RCLCPP_INFO(
                node_->get_logger(),
                "[%s] Full-body IK from %s: %s after %d iterations (1 mm after %d), %.3f mm and %.3f mrad off, "
                "base %.3f m %.3f rad, lift %.3f m, arm %.3f rad from rest state '%s'",
                group_name.c_str(), seed_name, result.reached ? "reached" : "missed", result.iterations,
                result.iterations_to_mm, result.position_error * 1000.0, result.orientation_error * 1000.0,
                std::hypot(sample[0] - base[0], sample[1] - base[1]),
                std::abs(std::remainder(sample[2] - base[2], 2.0 * M_PI)), lift_moved, from_rest,
                settings.rest_state.c_str());
            const std::string from = std::string(reasons.empty() ? "" : "; ") + "from " + seed_name + ", ";
            if (!result.reached) {
                reasons += from + "missed the goal";
                continue;
            }
            if (nearJointLimit(joints)) {
                reasons += from + "a joint ends on its limit";
                continue;
            }
            std::set<std::string> contacts;
            if (!goalHasClearance(sample, joints, &contacts)) {
                reasons += from + (touchesIdleArm(entry, contacts) ? "the idle arm (" + entry.idle_arm + ") is in the way"
                                                                    : "in collision or too close to it");
                continue;
            }
            if (view) {
                const double angle =
                    whole_body_goal::viewAngle(sample, view->camera, {goal.position.x, goal.position.y});
                if (angle > view->max_angle) {
                    char text[96];
                    std::snprintf(text, sizeof(text), "the target ends %.3f rad off the camera's axis", angle);
                    reasons += from + text;
                    continue;
                }
            }
            const BasePlan attempt = planToBase(entry, base, sample, joints, planning_time, canceled, plan, travel);
            if (canceled()) return cancelResult();
            if (attempt.success) {
                RCLCPP_INFO(
                    node_->get_logger(), "Whole-body goal on %s: full-body IK from %s, base travel %.3f m",
                    group_name.c_str(), seed_name, travel);
                return Outcome{true, false, ""};
            }
            reasons += from + (attempt.out_of_bounds ? std::string("the goal is outside the joint bounds")
                               : !attempt.spin.empty() ? "the plan spun"
                                                       : "planning failed with MoveIt code " +
                                                             std::to_string(attempt.code));
        }
        return fail("No usable full-body IK goal (" + reasons + ")");
    }

    Outcome planWithSampledBase(
        const Entry & entry, const std::string & group_name, const geometry_msgs::msg::Pose & goal,
        const BasePose & base, const GoalSettings & settings, const std::optional<whole_body_goal::ViewLimit> & view,
        const CancelCheck & canceled, MoveGroupInterface::Plan & plan, double & travel)
    {
        const auto samples = sampleBasePoses(entry, goal, base, settings.weights, view);
        const auto current = currentJoints();
        double planning_time;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            planning_time = planning_time_;
        }
        int with_ik = 0;
        int on_limit = 0;
        int idle_arm_contact = 0;
        int solved = 0;
        int planned = 0;
        int last_code = 0;
        std::string last_spin;
        const auto usable = [&](const BasePose & sample, whole_body_goal::Joints & joints) {
            if (canceled()) return false;
            if (!solveAtBase(entry, entry.arm->getName(), goal, sample, joints, settings.rest)) return false;
            ++with_ik;
            // Another sample costs nothing, and a goal on a joint limit can end just
            // past it, where the next plan starts out of bounds.
            if (nearJointLimit(joints)) {
                ++on_limit;
                return false;
            }
            // compute_ik only checks the links of its group, so the idle arm shows up here.
            std::set<std::string> contacts;
            if (!goalHasClearance(sample, joints, &contacts)) {
                if (touchesIdleArm(entry, contacts)) ++idle_arm_contact;
                return false;
            }
            ++solved;
            return true;
        };
        // A failed plan or a spinning plan moves on to the next candidate, because one
        // base pose can sit behind an obstacle while the next one does not. The poses in
        // view and the others each get max_plan_attempts plans.
        const int max_plan_attempts = 5;
        whole_body_goal::ViewFirstSearch search(
            samples, settings.weights, base, {goal.position.x, goal.position.y}, current, settings.rest,
            settings.max_candidates, max_plan_attempts);
        while (true) {
            const auto candidate = search.next(usable);
            if (canceled()) return cancelResult();
            if (!candidate) break;
            ++planned;
            const BasePose & sample = candidate->base;
            const BasePlan attempt =
                planToBase(entry, base, sample, candidate->joints, planning_time, canceled, plan, travel);
            if (attempt.out_of_bounds) return fail("Base goal outside the joint bounds on " + group_name);
            if (!attempt.success) {
                if (attempt.spin.empty()) last_code = attempt.code;
                else last_spin = attempt.spin;
                continue;
            }
            const auto & m = candidate->motion;
            std::string view_note;
            if (view) {
                const double angle =
                    whole_body_goal::viewAngle(sample, view->camera, {goal.position.x, goal.position.y});
                char text[64];
                std::snprintf(text, sizeof(text), ", %.3f rad off the camera's axis", angle);
                view_note = text;
                // The sampler falls back to poses out of view when no pose in view reaches
                // the goal, so the arm still reaches it, but the camera may not see it.
                if (angle > view->max_angle) {
                    RCLCPP_WARN(
                        node_->get_logger(),
                        "Whole-body goal on %s ends %.3f rad off %s's axis, past whole_body_max_view_angle %.3f: "
                        "no base pose in view reached it",
                        group_name.c_str(), angle, settings.view_frame.c_str(), view->max_angle);
                }
            }
            RCLCPP_INFO(
                node_->get_logger(),
                "Whole-body goal on %s: candidate %d of %d usable, cost %.3f (base %.3f m %.3f rad, "
                "facing %.3f rad off the target%s, lift %.3f m, arm %.3f rad, %.3f rad from rest state '%s')",
                group_name.c_str(), planned, solved, candidate->cost, m.base_xy, m.base_yaw, m.facing,
                view_note.c_str(), m.lift, m.armTotal(), m.restTotal(), settings.rest_state.c_str());
            return Outcome{true, false, ""};
        }
        if (canceled()) return cancelResult();
        if (solved == 0) {
            std::string idle_note;
            if (idle_arm_contact > 0) {
                idle_note = " The idle arm (" + entry.idle_arm + ") collided or lacked clearance in " +
                            std::to_string(idle_arm_contact) +
                            " IK solution(s): move it out of the way first, for example to standby with go_to_home.";
            }
            return fail("No base pose found to reach the target (" + std::to_string(samples.size()) + " samples: " +
                        std::to_string(with_ik) + " with an IK solution, " + std::to_string(on_limit) +
                        " of those on a joint limit, the rest in collision or too close to it)." + idle_note);
        }
        return fail("Planning Failed for " + std::to_string(planned) + " sampled base pose(s), last MoveIt code " +
                    std::to_string(last_code) + "." + last_spin);
    }

    static double totalTurn(const MoveGroupInterface::Plan & plan)
    {
        double turned = 0.0;
        const auto & points = plan.trajectory.multi_dof_joint_trajectory.points;
        for (size_t i = 1; i < points.size(); ++i) {
            const auto & a = points[i - 1].transforms.at(0).rotation;
            const auto & b = points[i].transforms.at(0).rotation;
            turned += std::abs(std::remainder(2.0 * (std::atan2(b.z, b.w) - std::atan2(a.z, a.w)), 2.0 * M_PI));
        }
        return turned;
    }

    static double basePathLength(const MoveGroupInterface::Plan & plan)
    {
        double length = 0.0;
        const auto & points = plan.trajectory.multi_dof_joint_trajectory.points;
        for (size_t i = 1; i < points.size(); ++i) {
            const auto & a = points[i - 1].transforms.at(0).translation;
            const auto & b = points[i].transforms.at(0).translation;
            length += std::hypot(b.x - a.x, b.y - a.y);
        }
        return length;
    }

    static double trajectoryDuration(const MoveGroupInterface::Plan & plan)
    {
        double duration = 0.0;
        const auto & joints = plan.trajectory.joint_trajectory.points;
        if (!joints.empty()) duration = rclcpp::Duration(joints.back().time_from_start).seconds();
        const auto & base = plan.trajectory.multi_dof_joint_trajectory.points;
        if (!base.empty()) duration = std::max(duration, rclcpp::Duration(base.back().time_from_start).seconds());
        return duration;
    }

    // A frozen or dead controller can hold execute() far longer than a client waits, and
    // the execution manager does not act on one controller's abort until it reaches that
    // controller. So execute() runs on its own thread while this loop watches for every
    // reason to stop. The thread owns copies of what it uses, so it stays safe if it
    // outlives this call or this object, and its copy of the ticket keeps the motion slot
    // taken until move_group has really finished.
    Outcome execute(
        const std::shared_ptr<MoveGroupInterface> & group, const MoveGroupInterface::Plan & plan,
        const CancelCheck & canceled, const MotionTicket & ticket)
    {
        double margin;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            margin = execution_margin_;
            aborted_controller_.clear();
            watched_controllers_ = controllersOf(plan);
            execution_started_ = node_->now();
            execution_ended_.reset();
            goals_before_execution_.clear();
            for (const auto & [controller, goals] : controller_goals_) {
                (void)controller;
                goals_before_execution_.insert(goals.begin(), goals.end());
            }
        }
        auto promise = std::make_shared<std::promise<int>>();
        const std::shared_future<int> future = promise->get_future().share();
        auto plan_copy = std::make_shared<MoveGroupInterface::Plan>(plan);
        // The follower has to hear of the motion before move_group starts it: a commander
        // that dies between two beats would otherwise leave nothing that stops an arm-only
        // plan. So the motion is announced at once, and goes out after the beat had time
        // to arrive.
        {
            std::lock_guard<std::mutex> lock(motion_->mutex);
            ++motion_->executing;
            std_msgs::msg::Bool beat;
            beat.data = true;
            alive_pub_->publish(beat);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        std::thread([group, plan_copy, promise, ticket, motion = motion_]() {
            int code = moveit_msgs::msg::MoveItErrorCodes::FAILURE;
            try {
                code = group->execute(*plan_copy).val;
            } catch (const std::exception &) {
                // The context shut down during the motion.
            }
            {
                std::lock_guard<std::mutex> lock(motion->mutex);
                --motion->executing;
            }
            promise->set_value(code);
        }).detach();

        // Trajectories run on the node's clock, and a simulator can run far below real
        // time, so the deadline is on that clock too. The wall clock bound catches a
        // clock that has stopped, where the first one never fires.
        const double allowed = 1.5 * trajectoryDuration(plan) + margin;
        const rclcpp::Time started = node_->now();
        const auto wall_deadline = std::chrono::steady_clock::now() + std::chrono::duration<double>(10.0 * allowed);
        while (future.wait_for(std::chrono::milliseconds(50)) != std::future_status::ready) {
            if (canceled()) return halt(group, future, ticket, cancelResult());
            std::string aborted;
            Uuid aborted_goal{};
            {
                std::lock_guard<std::mutex> lock(mutex_);
                aborted = aborted_controller_;
                aborted_goal = aborted_goal_;
            }
            if (!aborted.empty()) {
                return halt(
                    group, future, ticket, fail("Stopped: " + aborted + " aborted its goal"),
                    [this, aborted, aborted_goal]() { return abortReason(aborted, aborted_goal); });
            }
            const std::string nav2_action = nav2ActiveAction();
            if (!nav2_action.empty()) {
                return halt(group, future, ticket, fail("Stopped: Nav2 took a goal on " + nav2_action));
            }
            if ((node_->now() - started).seconds() > allowed || std::chrono::steady_clock::now() > wall_deadline) {
                return halt(
                    group, future, ticket,
                    fail("Execution deadline of " + std::to_string(allowed) + " s exceeded: stop sent"));
            }
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            execution_ended_ = node_->now();
        }
        const int code = future.get();
        if (canceled()) return cancelResult();
        if (code != moveit_msgs::msg::MoveItErrorCodes::SUCCESS) {
            std::string status = "Execution Failed, MoveIt code " + std::to_string(code);
            // A server that aborts also stops move_group (the base follower sends a stop
            // event first), so execute() can end before the abort reaches the status topic.
            // The end time has no margin: a controller clock slightly ahead can drop the
            // reason, which is better than naming another client's later abort.
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(300);
            while (true) {
                std::string aborted;
                Uuid aborted_goal{};
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    aborted = aborted_controller_;
                    aborted_goal = aborted_goal_;
                }
                if (!aborted.empty()) {
                    status += ": " + aborted + " aborted its goal" + abortReason(aborted, aborted_goal);
                    break;
                }
                if (std::chrono::steady_clock::now() > deadline) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
            return fail(status);
        }
        return Outcome{true, false, "Success"};
    }

    // The server's own reason for an abort, such as the base follower's collision monitor
    // stop or stall, in parentheses, or nothing when the server does not answer in time.
    std::string abortReason(const std::string & controller, const Uuid & goal)
    {
        const auto client = result_clients_.find(controller);
        if (client == result_clients_.end() || !client->second->service_is_ready()) return "";
        auto request = std::make_shared<GetResultService::Request>();
        request->goal_id.uuid = goal;
        auto future = client->second->async_send_request(request);
        if (future.wait_for(std::chrono::milliseconds(500)) != std::future_status::ready) {
            client->second->remove_pending_request(future);
            return "";
        }
        // get() hands over the only reference to the response, so it is kept here.
        const auto response = future.get();
        const std::string & reason = response->result.error_string;
        return reason.empty() ? "" : " (" + reason + ")";
    }

    // stop() only reaches what the execution manager is already running. A request still on
    // its way to move_group would start after it, so the stop repeats until execute() ends.
    // The caller gets its answer after 10 s at most, and a thread carries on the repeats.
    // That thread keeps the motion slot, so no later goal can start while it still sends
    // stops: one of them could otherwise end that goal. The detail, such as an abort reason,
    // is fetched after the stops, and after the thread has taken them over, so it delays none.
    static Outcome halt(
        const std::shared_ptr<MoveGroupInterface> & group, const std::shared_future<int> & future,
        const MotionTicket & ticket, Outcome outcome, const std::function<std::string()> & detail = {})
    {
        const auto give_up = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        const bool finished = stopUntilFinished(group, future, give_up);
        if (!finished) {
            std::thread([group, future, ticket]() {
                // A stop went out just before this thread started.
                if (future.wait_for(std::chrono::milliseconds(500)) == std::future_status::ready) return;
                stopUntilFinished(group, future, std::chrono::steady_clock::time_point::max());
            }).detach();
        }
        if (detail) outcome.status += detail();
        if (!finished) {
            outcome.status +=
                " (move_group has not finished: the stop repeats, and new whole-body and arm goals stay refused, "
                "until it does)";
        }
        return outcome;
    }

    // Returns whether execute() finished before the given time. No stop goes out once it has.
    static bool stopUntilFinished(
        const std::shared_ptr<MoveGroupInterface> & group, const std::shared_future<int> & future,
        std::chrono::steady_clock::time_point give_up)
    {
        while (future.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
            if (!rclcpp::ok()) return true;
            try {
                group->stop();
            } catch (const std::exception &) {
                return true;  // The context shut down.
            }
            if (std::chrono::steady_clock::now() > give_up) return false;
            future.wait_for(std::chrono::milliseconds(500));
        }
        return true;
    }

    std::shared_ptr<rclcpp::Node> node_;
    rclcpp::CallbackGroup::SharedPtr callback_group_;
    std::shared_ptr<tf2_ros::Buffer> tf_buffer_;
    rclcpp::Client<moveit_msgs::srv::GetPlanningScene>::SharedPtr get_planning_scene_;
    moveit::core::RobotModelConstPtr model_;
    rclcpp::Client<moveit_msgs::srv::GetPositionIK>::SharedPtr compute_ik_;
    rclcpp::Client<moveit_msgs::srv::GetStateValidity>::SharedPtr state_validity_;
    rclcpp::Client<std_srvs::srv::Empty>::SharedPtr clear_octomap_;
    rclcpp_action::Client<FollowJointTrajectory>::SharedPtr base_server_;
    std::vector<rclcpp::Subscription<action_msgs::msg::GoalStatusArray>::SharedPtr> nav2_status_subs_;
    std::vector<rclcpp::Subscription<action_msgs::msg::GoalStatusArray>::SharedPtr> controller_status_subs_;
    // Filled in the constructor only, so it is read without the lock.
    std::map<std::string, rclcpp::Client<GetResultService>::SharedPtr> result_clients_;
    rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_state_sub_;
    rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr alive_pub_;
    rclcpp::TimerBase::SharedPtr alive_timer_;
    std::function<void()> on_motion_success_;

    // Planning attempts of each whole-body plan. MoveIt runs them in parallel threads, stops
    // once each has found a path and combines their paths, so a plan takes about as long as
    // one attempt. In the planning benchmark, 4 attempts halved the plans that failed
    // validation.
    static constexpr unsigned int kPlanningAttempts = 4;
    // How often planRetryingInvalid plans again after INVALID_MOTION_PLAN.
    static constexpr int kInvalidPlanRetries = 2;

    std::map<std::string, Entry> entries_;
    std::string base_mode_;
    std::mt19937 rng_;

    // Guards everything below.
    std::mutex mutex_;
    std::string planner_id_;
    double planning_time_{5.0};
    double velocity_scaling_{1.0};
    double acceleration_scaling_{1.0};
    double goal_joint_tolerance_{0.001};
    double execution_margin_{15.0};
    whole_body_goal::Weights weights_;
    std::string rest_state_{whole_body_goal::kDefaultRestState};
    std::size_t max_candidates_{whole_body_goal::kDefaultCandidates};
    double max_view_angle_{M_PI};
    std::string view_frame_{whole_body_goal::kDefaultViewFrame};
    std::string ik_solver_{"full_body"};
    std::map<std::string, Nav2Status> nav2_status_;
    // The goals each controller's status topic lists, and which of them existed before
    // the current execution: only a new goal on a controller of the plan is its abort.
    std::map<std::string, std::set<Uuid>> controller_goals_;
    std::set<Uuid> goals_before_execution_;
    std::set<std::string> watched_controllers_;
    rclcpp::Time execution_started_{0, 0, RCL_ROS_TIME};
    // Set once move_group has returned. Empty while the execution runs.
    std::optional<rclcpp::Time> execution_ended_;
    std::string aborted_controller_;
    Uuid aborted_goal_{};
    std::map<std::string, double> joint_positions_;
    std::map<std::string, StoredPlan> stored_;

    // Shared with the tickets and the execute threads, which can outlive this object.
    std::shared_ptr<MotionState> motion_{std::make_shared<MotionState>()};
};
