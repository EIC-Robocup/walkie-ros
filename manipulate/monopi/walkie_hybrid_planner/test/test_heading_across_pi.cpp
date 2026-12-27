// HybridPlanner with a stand-in optimizer that, like the real one, returns the base heading unwrapped.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>
#include <moveit/planning_interface/planning_interface.hpp>
#include <moveit/planning_scene/planning_scene.hpp>
#include <moveit/robot_state/conversions.hpp>
#include <moveit/robot_trajectory/robot_trajectory.hpp>
#include <moveit/utils/robot_model_test_utils.hpp>
#include <pluginlib/class_loader.hpp>
#include <rclcpp/rclcpp.hpp>
#include <walkie_hybrid_planner/srv/optimize_path.hpp>

namespace
{
using OptimizePath = walkie_hybrid_planner::srv::OptimizePath;
constexpr char GROUP[] = "whole_body";
constexpr char HEADING[] = "base/theta";
constexpr char SERVICE[] = "/test_heading_across_pi/optimize";

class HybridPlannerHeading : public testing::Test
{
protected:
  void SetUp() override
  {
    moveit::core::RobotModelBuilder builder("robot", "base_link");
    builder.addChain("base_link->arm", "revolute");
    builder.addVirtualJoint("map", "base_link", "planar", "base");
    builder.addGroup({}, { "base", "base_link-arm-joint" }, GROUP);
    ASSERT_TRUE(builder.isValid());
    model_ = builder.build();

    server_ = rclcpp::Node::make_shared("stand_in_optimizer");
    service_ = server_->create_service<OptimizePath>(
        SERVICE, [](const OptimizePath::Request::SharedPtr req, OptimizePath::Response::SharedPtr res) {
          straightPath(*req, *res);
        });
    executor_.add_node(server_);
    spin_ = std::thread([this] { executor_.spin(); });

    node_ = rclcpp::Node::make_shared(
        "test_heading_across_pi",
        rclcpp::NodeOptions().parameter_overrides(
            { { "MonoPi.optimizer_service", SERVICE }, { "MonoPi.repeat_window", 0.0 } }));
    planner_ = loader_.createSharedInstance("walkie_hybrid_planner/HybridPlanner");
    ASSERT_TRUE(planner_->initialize(model_, node_, "MonoPi"));
  }

  void TearDown() override
  {
    planner_.reset();
    executor_.cancel();
    if (spin_.joinable())
      spin_.join();
  }

  static void straightPath(const OptimizePath::Request& req, OptimizePath::Response& res)
  {
    constexpr int POINTS = 9;
    for (int i = 0; i < POINTS; ++i)
      for (std::size_t j = 0; j < req.joint_names.size(); ++j)
      {
        const auto at = std::find(req.state_names.begin(), req.state_names.end(), req.joint_names[j]);
        const double start = req.state_positions[at - req.state_names.begin()];
        double change = req.goal_positions[j] - start;
        if (req.joint_names[j] == HEADING)
          change = std::remainder(change, 2.0 * M_PI);
        res.positions.push_back(start + change * i / (POINTS - 1));
      }
    res.candidate_lengths.push_back(POINTS);
    res.stage = "stand-in";
    res.success = true;
  }

  // The optimizer's path between two headings. Waits for the planner to discover the stand-in, since it
  // plans with OMPL until then.
  robot_trajectory::RobotTrajectoryPtr plan(double from, double to)
  {
    auto scene = std::make_shared<planning_scene::PlanningScene>(model_);
    moveit::core::RobotState start(model_);
    start.setToDefaultValues();
    start.setVariablePosition(HEADING, from);
    start.update();

    planning_interface::MotionPlanRequest req;
    req.group_name = GROUP;
    req.allowed_planning_time = 1.0;
    moveit::core::robotStateToRobotStateMsg(start, req.start_state);
    req.goal_constraints.resize(1);
    for (const auto& name : model_->getJointModelGroup(GROUP)->getVariableNames())
    {
      moveit_msgs::msg::JointConstraint goal;
      goal.joint_name = name;
      goal.position = name == HEADING ? to : start.getVariablePosition(name);
      goal.weight = 1.0;
      req.goal_constraints[0].joint_constraints.push_back(goal);
    }

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
    while (std::chrono::steady_clock::now() < deadline)
    {
      moveit_msgs::msg::MoveItErrorCodes error;
      planning_interface::MotionPlanResponse res;
      planner_->getPlanningContext(scene, req, error)->solve(res);
      if (res.planner_id == "MonoPi")
        return res.trajectory;
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    return nullptr;
  }

  static double turned(const robot_trajectory::RobotTrajectory& trajectory)
  {
    double sum = 0.0;
    for (std::size_t i = 1; i < trajectory.getWayPointCount(); ++i)
      sum += std::abs(std::remainder(trajectory.getWayPoint(i).getVariablePosition(HEADING) -
                                         trajectory.getWayPoint(i - 1).getVariablePosition(HEADING),
                                     2.0 * M_PI));
    return sum;
  }

  moveit::core::RobotModelPtr model_;
  rclcpp::Node::SharedPtr server_, node_;
  rclcpp::Service<OptimizePath>::SharedPtr service_;
  rclcpp::executors::SingleThreadedExecutor executor_;
  std::thread spin_;
  pluginlib::ClassLoader<planning_interface::PlannerManager> loader_{ "moveit_core",
                                                                      "planning_interface::PlannerManager" };
  std::shared_ptr<planning_interface::PlannerManager> planner_;
};

TEST_F(HybridPlannerHeading, TurnsTheShortWayAcrossPiWithoutDoublingBack)
{
  for (const double sign : { 1.0, -1.0 })
  {
    const auto trajectory = plan(3.0 * sign, -3.0 * sign);
    ASSERT_TRUE(trajectory) << "no optimizer path";
    EXPECT_NEAR(turned(*trajectory), 2.0 * M_PI - 6.0, 1e-6);
    EXPECT_NEAR(trajectory->getLastWayPoint().getVariablePosition(HEADING), -3.0 * sign, 1e-9);
  }
}

TEST_F(HybridPlannerHeading, KeepsATurnThatDoesNotCrossPi)
{
  const auto trajectory = plan(-0.5, 1.5);
  ASSERT_TRUE(trajectory) << "no optimizer path";
  EXPECT_NEAR(turned(*trajectory), 2.0, 1e-6);
  EXPECT_NEAR(trajectory->getLastWayPoint().getVariablePosition(HEADING), 1.5, 1e-9);
}
}  // namespace

int main(int argc, char** argv)
{
  testing::InitGoogleTest(&argc, argv);
  rclcpp::init(argc, argv);
  const int result = RUN_ALL_TESTS();
  rclcpp::shutdown();
  return result;
}
