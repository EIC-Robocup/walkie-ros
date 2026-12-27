// Which part of a whole-body trajectory the robot still has to drive, and the robot states to
// collision-check in it. MoveIt's execute_trajectory does not look at the planning scene, so the
// commander checks the path ahead itself while the base moves.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <map>
#include <string>
#include <vector>

#include <geometry_msgs/msg/transform.hpp>
#include <moveit_msgs/msg/robot_state.hpp>
#include <moveit_msgs/msg/robot_trajectory.hpp>

namespace path_watch
{

inline double yaw(const geometry_msgs::msg::Quaternion & q)
{
    return std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z));
}

// Waypoint i as a diff on the current state, so the joints the plan does not move and the attached
// objects stay as they are.
inline moveit_msgs::msg::RobotState waypointState(
    const moveit_msgs::msg::RobotTrajectory & trajectory, std::size_t i)
{
    moveit_msgs::msg::RobotState state;
    state.is_diff = true;
    const auto & joints = trajectory.joint_trajectory;
    if (i < joints.points.size()) {
        state.joint_state.header.frame_id = joints.header.frame_id;
        state.joint_state.name = joints.joint_names;
        state.joint_state.position = joints.points[i].positions;
    }
    const auto & base = trajectory.multi_dof_joint_trajectory;
    state.multi_dof_joint_state.header.frame_id = base.header.frame_id;
    state.multi_dof_joint_state.joint_names = base.joint_names;
    state.multi_dof_joint_state.transforms = base.points.at(i).transforms;
    return state;
}

// The waypoint closest to where the robot is, from `first` up to where the plan would be `elapsed`
// seconds after the start. The controllers can fall behind the plan but never run ahead of it, so a
// path that crosses itself cannot make the search skip a part that is still to come.
inline std::size_t reachedWaypoint(
    const moveit_msgs::msg::RobotTrajectory & trajectory, const std::map<std::string, double> & joints,
    const geometry_msgs::msg::Transform & base, std::size_t first, double elapsed)
{
    const auto & arm = trajectory.joint_trajectory;
    const auto & drive = trajectory.multi_dof_joint_trajectory.points;
    std::size_t best = first;
    double best_distance = -1.0;
    for (std::size_t i = first; i < drive.size(); ++i) {
        const auto & time = drive[i].time_from_start;
        if (i > first && time.sec + 1e-9 * time.nanosec > elapsed) break;
        const auto & goal = drive[i].transforms.at(0);
        double distance = std::hypot(goal.translation.x - base.translation.x,
                                     goal.translation.y - base.translation.y);
        distance += std::abs(std::remainder(yaw(goal.rotation) - yaw(base.rotation), 2.0 * M_PI));
        if (i < arm.points.size()) {
            for (std::size_t j = 0; j < arm.joint_names.size(); ++j) {
                const auto it = joints.find(arm.joint_names[j]);
                if (it != joints.end()) distance += std::abs(arm.points[i].positions[j] - it->second);
            }
        }
        if (best_distance < 0.0 || distance < best_distance) {
            best = i;
            best_distance = distance;
        }
    }
    return best;
}

// At most `most` waypoints spread evenly from `first` to the last one, which is always included.
inline std::vector<std::size_t> waypointsToCheck(std::size_t first, std::size_t count, std::size_t most)
{
    std::vector<std::size_t> picked;
    if (first >= count || most == 0) return picked;
    const std::size_t left = count - first;
    const std::size_t n = std::min(left, most);
    for (std::size_t k = 1; k <= n; ++k) picked.push_back(first + (k * left) / n - 1);
    return picked;
}

}  // namespace path_watch
