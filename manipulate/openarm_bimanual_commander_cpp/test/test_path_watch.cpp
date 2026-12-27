#include <gtest/gtest.h>

#include "../src/path_watch.hpp"

namespace
{

geometry_msgs::msg::Transform at(double x, double y, double theta)
{
    geometry_msgs::msg::Transform t;
    t.translation.x = x;
    t.translation.y = y;
    t.rotation.z = std::sin(theta / 2.0);
    t.rotation.w = std::cos(theta / 2.0);
    return t;
}

struct Waypoint { double x, y, theta, joint; };

// One waypoint per second.
moveit_msgs::msg::RobotTrajectory plan(const std::vector<Waypoint> & waypoints)
{
    moveit_msgs::msg::RobotTrajectory trajectory;
    trajectory.joint_trajectory.joint_names = {"lift_joint"};
    trajectory.multi_dof_joint_trajectory.header.frame_id = "map";
    trajectory.multi_dof_joint_trajectory.joint_names = {"virtual_joint"};
    int second = 0;
    for (const auto & w : waypoints) {
        trajectory_msgs::msg::JointTrajectoryPoint arm;
        arm.positions = {w.joint};
        arm.time_from_start.sec = second;
        trajectory.joint_trajectory.points.push_back(arm);
        trajectory_msgs::msg::MultiDOFJointTrajectoryPoint base;
        base.transforms = {at(w.x, w.y, w.theta)};
        base.time_from_start.sec = second++;
        trajectory.multi_dof_joint_trajectory.points.push_back(base);
    }
    return trajectory;
}

}  // namespace

TEST(PathWatch, FindsTheWaypointTheRobotIsAt)
{
    const auto p = plan({{0, 0, 0, 0}, {1, 0, 0, 0}, {2, 0, 0, 0}, {3, 0, 0, 0}});
    EXPECT_EQ(path_watch::reachedWaypoint(p, {{"lift_joint", 0.0}}, at(1.9, 0, 0), 0, 10.0), 2u);
}

TEST(PathWatch, NeverGoesBack)
{
    const auto p = plan({{0, 0, 0, 0}, {1, 0, 0, 0}, {2, 0, 0, 0}, {3, 0, 0, 0}});
    EXPECT_EQ(path_watch::reachedWaypoint(p, {}, at(0, 0, 0), 2, 10.0), 2u);
}

TEST(PathWatch, DoesNotSkipAheadWhereThePathCrossesItself)
{
    const auto p = plan({{0, 0, 0, 0}, {1, 0, 0, 0}, {1, 1, 0, 0}, {0, 0, 0, 0}});
    EXPECT_EQ(path_watch::reachedWaypoint(p, {}, at(0, 0, 0), 0, 0.5), 0u);
}

TEST(PathWatch, SeesProgressOfTheJointsWhileTheBaseStands)
{
    const auto p = plan({{0, 0, 0, 0.0}, {0, 0, 0, 0.3}, {0, 0, 0, 0.6}});
    EXPECT_EQ(path_watch::reachedWaypoint(p, {{"lift_joint", 0.31}}, at(0, 0, 0), 0, 10.0), 1u);
}

TEST(PathWatch, ComparesHeadingsTheShortWay)
{
    const auto p = plan({{0, 0, 2.0, 0}, {0, 0, 3.1, 0}});
    EXPECT_EQ(path_watch::reachedWaypoint(p, {}, at(0, 0, -3.1), 0, 10.0), 1u);
}

TEST(PathWatch, ChecksEveryWaypointOfAShortPathAndTheLastOfALongOne)
{
    EXPECT_EQ(path_watch::waypointsToCheck(1, 4, 25), (std::vector<std::size_t>{1, 2, 3}));
    const auto some = path_watch::waypointsToCheck(10, 200, 25);
    EXPECT_EQ(some.size(), 25u);
    EXPECT_GE(some.front(), 10u);
    EXPECT_EQ(some.back(), 199u);
    EXPECT_TRUE(path_watch::waypointsToCheck(4, 4, 25).empty());
}

TEST(PathWatch, WaypointStateIsADiffWithTheBaseInThePlansFrame)
{
    const auto state = path_watch::waypointState(plan({{0, 0, 0, 0}, {1, 2, 0, 0.5}}), 1);
    EXPECT_TRUE(state.is_diff);
    EXPECT_EQ(state.joint_state.position, std::vector<double>{0.5});
    EXPECT_EQ(state.multi_dof_joint_state.header.frame_id, "map");
    EXPECT_DOUBLE_EQ(state.multi_dof_joint_state.transforms.at(0).translation.y, 2.0);
}
