#include <gtest/gtest.h>

#include <geometry_msgs/msg/pose.hpp>
#include <moveit/utils/robot_model_test_utils.hpp>

#include <algorithm>
#include <cmath>
#include <map>
#include <string>

#include "../src/dls_ik_moveit.hpp"

namespace
{

geometry_msgs::msg::Pose origin(double x, double y, double z, double roll = 0.0)
{
    geometry_msgs::msg::Pose pose;
    pose.position.x = x;
    pose.position.y = y;
    pose.position.z = z;
    pose.orientation.x = std::sin(roll / 2.0);
    pose.orientation.w = std::cos(roll / 2.0);
    return pose;
}

// A planar base, a vertical lift offset from the base centre, and four arm joints with
// mixed axes and offsets, in the shape of the robot's whole_body_* groups.
moveit::core::RobotModelPtr toyRobot()
{
    moveit::core::RobotModelBuilder builder("toy", "base_footprint");
    builder.addChain("base_footprint->lift_link", "prismatic", {origin(0.1, 0.0, 0.3)}, urdf::Vector3(0, 0, 1));
    builder.addChain("lift_link->link1", "revolute", {origin(0.05, 0.2, 0.4)}, urdf::Vector3(0, 0, 1));
    builder.addChain("link1->link2", "revolute", {origin(0.0, 0.0, 0.1, 0.3)}, urdf::Vector3(0, 1, 0));
    builder.addChain("link2->link3", "revolute", {origin(0.3, 0.0, 0.0)}, urdf::Vector3(1, 0, 0));
    builder.addChain("link3->hand", "revolute", {origin(0.25, 0.0, 0.05)}, urdf::Vector3(0, 1, 0));
    builder.addVirtualJoint("map", "base_footprint", "planar", "virtual_joint");
    builder.addGroup(
        {}, {"virtual_joint", "base_footprint-lift_link-joint", "lift_link-link1-joint", "link1-link2-joint",
             "link2-link3-joint", "link3-hand-joint"},
        "whole_body");
    EXPECT_TRUE(builder.isValid());
    return builder.build();
}

std::map<std::string, double> sampleState(double theta)
{
    return {{"virtual_joint/x", 0.4},          {"virtual_joint/y", -0.3},     {"virtual_joint/theta", theta},
            {"base_footprint-lift_link-joint", 0.05}, {"lift_link-link1-joint", 0.3}, {"link1-link2-joint", -0.5},
            {"link2-link3-joint", 0.7},        {"link3-hand-joint", 0.4}};
}

}  // namespace

TEST(DlsIkMoveIt, JacobianMatchesFiniteDifferences)
{
    const auto model = toyRobot();
    dls_ik::MoveItChain chain(model, "whole_body", "hand");
    ASSERT_EQ(chain.variables().size(), 8u);
    for (const double theta : {0.0, 2.0, -2.9}) {
        const Eigen::VectorXd q = chain.vector(sampleState(theta));
        Eigen::Isometry3d tip;
        Eigen::MatrixXd jacobian;
        chain.kinematics(q, tip, jacobian);
        const double h = 1e-6;
        for (Eigen::Index c = 0; c < q.size(); ++c) {
            Eigen::VectorXd plus = q, minus = q;
            plus[c] += h;
            minus[c] -= h;
            Eigen::Isometry3d tip_plus, tip_minus;
            Eigen::MatrixXd unused;
            chain.kinematics(plus, tip_plus, unused);
            chain.kinematics(minus, tip_minus, unused);
            const Eigen::Vector3d linear = (tip_plus.translation() - tip_minus.translation()) / (2.0 * h);
            const Eigen::AngleAxisd turn(tip_plus.linear() * tip_minus.linear().transpose());
            const Eigen::Vector3d angular = turn.angle() * turn.axis() / (2.0 * h);
            EXPECT_LT((jacobian.block<3, 1>(0, c) - linear).norm(), 1e-6)
                << chain.variables()[static_cast<size_t>(c)] << " at theta " << theta;
            EXPECT_LT((jacobian.block<3, 1>(3, c) - angular).norm(), 1e-6)
                << chain.variables()[static_cast<size_t>(c)] << " at theta " << theta;
        }
    }
}

TEST(DlsIkMoveIt, SolvesTheWholeBodyAndHoldsWhatItIsNotGiven)
{
    const auto model = toyRobot();
    dls_ik::MoveItChain chain(model, "whole_body", "hand");
    const auto current = sampleState(0.5);
    const std::map<std::string, double> rest = {
        {"lift_link-link1-joint", 0.0}, {"link1-link2-joint", 0.0}, {"link2-link3-joint", 0.0},
        {"link3-hand-joint", 0.0}};

    // A target the robot reaches 1.5 m to the side, so the arm alone cannot.
    auto goal_state = sampleState(1.2);
    goal_state["virtual_joint/y"] += 1.5;
    goal_state["link1-link2-joint"] = 0.2;
    Eigen::Isometry3d target;
    Eigen::MatrixXd unused;
    chain.kinematics(chain.vector(goal_state), target, unused);

    const Eigen::VectorXd seed = chain.vector(current);
    const auto whole = dls_ik::solve(
        chain.function(), chain.joints(current, rest, dls_ik::Free::WholeBody), seed, target);
    EXPECT_TRUE(whole.reached) << whole.position_error << " m, " << whole.orientation_error << " rad";

    const auto arm = dls_ik::solve(
        chain.function(), chain.joints(current, rest, dls_ik::Free::ArmAndLift), seed, target);
    EXPECT_FALSE(arm.reached);
    EXPECT_EQ(arm.q.head<3>(), seed.head<3>());

    const auto held = dls_ik::solve(chain.function(), chain.joints(current, rest, dls_ik::Free::Arm), seed, target);
    EXPECT_EQ(held.q.head<4>(), seed.head<4>());
}

TEST(DlsIkMoveIt, TurnsTheBaseTowardAGivenHeading)
{
    const auto model = toyRobot();
    dls_ik::MoveItChain chain(model, "whole_body", "hand");
    const auto current = sampleState(0.5);
    const std::map<std::string, double> rest = {
        {"lift_link-link1-joint", 0.0}, {"link1-link2-joint", 0.0}, {"link2-link3-joint", 0.0},
        {"link3-hand-joint", 0.0}};
    auto goal_state = sampleState(1.2);
    goal_state["virtual_joint/y"] += 1.5;
    goal_state["link1-link2-joint"] = 0.2;
    Eigen::Isometry3d target;
    Eigen::MatrixXd unused;
    chain.kinematics(chain.vector(goal_state), target, unused);

    // The same heading, given one turn away, to show that it wraps.
    const double heading = 1.2 - 2.0 * M_PI;
    const Eigen::VectorXd seed = chain.vector(current);
    const auto held = dls_ik::solve(
        chain.function(), chain.joints(current, rest, dls_ik::Free::WholeBody), seed, target);
    const auto turned = dls_ik::solve(
        chain.function(), chain.joints(current, rest, dls_ik::Free::WholeBody, heading), seed, target);
    ASSERT_TRUE(held.reached);
    ASSERT_TRUE(turned.reached);
    const auto theta = static_cast<Eigen::Index>(
        std::find(chain.variables().begin(), chain.variables().end(), "virtual_joint/theta") -
        chain.variables().begin());
    const double held_off = std::abs(dls_ik::wrapAngle(held.q[theta] - heading));
    const double turned_off = std::abs(dls_ik::wrapAngle(turned.q[theta] - heading));
    EXPECT_LT(turned_off, held_off - 0.1) << "held " << held.q[theta] << ", turned " << turned.q[theta];
}

TEST(DlsIkMoveIt, KeepsTheArmOffItsStops)
{
    const auto model = toyRobot();
    dls_ik::MoveItChain chain(model, "whole_body", "hand");
    auto current = sampleState(0.5);
    current["link3-hand-joint"] = 2.8;
    const std::map<std::string, double> rest = {
        {"lift_link-link1-joint", 0.0}, {"link1-link2-joint", 0.0}, {"link2-link3-joint", 0.0},
        {"link3-hand-joint", 0.0}};
    // The arm alone, toward a target posed with the last joint past its stop at pi, so the hand
    // step drives that joint into the stop.
    auto goal_state = current;
    goal_state["link3-hand-joint"] = M_PI + 0.3;
    Eigen::Isometry3d target;
    Eigen::MatrixXd unused;
    chain.kinematics(chain.vector(goal_state), target, unused);

    const auto result = dls_ik::solve(
        chain.function(), chain.joints(current, rest, dls_ik::Free::Arm), chain.vector(current), target);
    // Farther from every stop than WholeBodyOption's 0.01 rad joint-limit check.
    const auto & v = chain.variables();
    for (const auto & [name, unused_rest] : rest) {
        const auto i = static_cast<Eigen::Index>(std::find(v.begin(), v.end(), name) - v.begin());
        EXPECT_GT(M_PI - std::abs(result.q[i]), 0.01) << name << " at " << result.q[i];
    }
}

TEST(DlsIkMoveIt, JointsFollowTheReportsRoles)
{
    const auto model = toyRobot();
    dls_ik::MoveItChain chain(model, "whole_body", "hand");
    const auto current = sampleState(0.5);
    const std::map<std::string, double> rest = {{"link1-link2-joint", -0.2}};
    const auto joints = chain.joints(current, rest, dls_ik::Free::ArmAndLift);
    const auto at = [&](const std::string & name) {
        const auto & v = chain.variables();
        return joints[static_cast<size_t>(std::find(v.begin(), v.end(), name) - v.begin())];
    };
    EXPECT_FALSE(at("virtual_joint/x").active);
    EXPECT_DOUBLE_EQ(at("virtual_joint/x").damping, dls_ik::kBaseDamping);
    EXPECT_TRUE(at("virtual_joint/theta").wraps);
    EXPECT_FALSE(at("virtual_joint/y").wraps);
    EXPECT_TRUE(at("base_footprint-lift_link-joint").active);
    EXPECT_DOUBLE_EQ(at("base_footprint-lift_link-joint").damping, dls_ik::kBaseDamping);
    EXPECT_DOUBLE_EQ(at("base_footprint-lift_link-joint").rest, 0.05);
    EXPECT_DOUBLE_EQ(at("base_footprint-lift_link-joint").gain, dls_ik::kHoldGain);
    EXPECT_DOUBLE_EQ(at("link1-link2-joint").damping, dls_ik::kArmDamping);
    EXPECT_DOUBLE_EQ(at("link1-link2-joint").rest, -0.2);
    EXPECT_DOUBLE_EQ(at("link1-link2-joint").gain, dls_ik::kRestGain);
    // The revolute arm is solved kLimitMargin inside the model's stops, -pi and pi here.
    EXPECT_DOUBLE_EQ(at("link1-link2-joint").lower, -M_PI + dls_ik::kLimitMargin);
    EXPECT_DOUBLE_EQ(at("link1-link2-joint").upper, M_PI - dls_ik::kLimitMargin);
    // An arm joint without a rest value is held where it is.
    EXPECT_DOUBLE_EQ(at("link2-link3-joint").rest, 0.7);
    const auto & v = chain.variables();
    const auto index = [&](const std::string & name) {
        return static_cast<size_t>(std::find(v.begin(), v.end(), name) - v.begin());
    };
    EXPECT_FALSE(chain.joints(current, rest, dls_ik::Free::Arm)[index("base_footprint-lift_link-joint")].active);
    EXPECT_TRUE(chain.joints(current, rest, dls_ik::Free::WholeBody)[0].active);
    // A given heading draws the base's heading alone, harder than the hold.
    const auto turned = chain.joints(current, rest, dls_ik::Free::WholeBody, 1.0);
    EXPECT_DOUBLE_EQ(turned[index("virtual_joint/theta")].rest, 1.0);
    EXPECT_DOUBLE_EQ(turned[index("virtual_joint/theta")].gain, dls_ik::kHeadingGain);
    EXPECT_DOUBLE_EQ(turned[index("virtual_joint/x")].rest, 0.4);
    EXPECT_DOUBLE_EQ(turned[index("virtual_joint/x")].gain, dls_ik::kHoldGain);
}

TEST(DlsIkMoveIt, LeavesARangeNarrowerThanTwoMarginsAsTheModelGivesIt)
{
    const auto model = toyRobot();
    moveit::core::VariableBounds narrow;
    narrow.position_bounded_ = true;
    narrow.min_position_ = 0.1;
    narrow.max_position_ = 0.1 + 1.5 * dls_ik::kLimitMargin;
    model->getJointModel("link2-link3-joint")->setVariableBounds("link2-link3-joint", narrow);
    dls_ik::MoveItChain chain(model, "whole_body", "hand");
    const auto joints = chain.joints(sampleState(0.5), {}, dls_ik::Free::Arm);
    const auto & v = chain.variables();
    const auto & joint = joints[static_cast<size_t>(std::find(v.begin(), v.end(), "link2-link3-joint") - v.begin())];
    EXPECT_DOUBLE_EQ(joint.lower, narrow.min_position_);
    EXPECT_DOUBLE_EQ(joint.upper, narrow.max_position_);
}

TEST(DlsIkMoveIt, NamesTheFirstJointWithoutAFiniteValue)
{
    const auto model = toyRobot();
    dls_ik::MoveItChain chain(model, "whole_body", "hand");
    auto state = sampleState(0.5);
    EXPECT_EQ(chain.unknown(state), "");
    state.erase("base_footprint-lift_link-joint");
    EXPECT_EQ(chain.unknown(state), "base_footprint-lift_link-joint");
    state["base_footprint-lift_link-joint"] = 0.05;
    state["link2-link3-joint"] = std::nan("");
    EXPECT_EQ(chain.unknown(state), "link2-link3-joint");
}
