// The UnwrapBaseHeading plugin followed by the time parameterization, as in config/ompl_planning.yaml.

#include <cmath>
#include <memory>
#include <vector>

#include <gtest/gtest.h>
#include <moveit/planning_interface/planning_response_adapter.hpp>
#include <moveit/robot_trajectory/robot_trajectory.hpp>
#include <moveit/trajectory_processing/time_optimal_trajectory_generation.hpp>
#include <moveit/utils/robot_model_test_utils.hpp>
#include <pluginlib/class_loader.hpp>

namespace
{
constexpr char HEADING[] = "base/theta";
constexpr double LIMIT = 1.0;      // rad/s, rad/s^2

class UnwrapBaseHeading : public testing::Test
{
protected:
  void SetUp() override
  {
    moveit::core::RobotModelBuilder builder("robot", "base_link");
    builder.addChain("base_link->arm", "revolute");
    builder.addVirtualJoint("map", "base_link", "planar", "base");
    builder.addGroup({}, { "base", "base_link-arm-joint" }, "whole_body");
    ASSERT_TRUE(builder.isValid());
    model_ = builder.build();
    adapter_ = loader_.createSharedInstance("openarm_bimanual_moveit_config/UnwrapBaseHeading");
  }

  planning_interface::MotionPlanResponse path(const std::vector<double>& headings) const
  {
    planning_interface::MotionPlanResponse res;
    res.trajectory = std::make_shared<robot_trajectory::RobotTrajectory>(model_, "whole_body");
    for (const double heading : headings)
    {
      moveit::core::RobotState state(model_);
      state.setToDefaultValues();
      state.setVariablePosition(HEADING, heading);
      state.update();
      res.trajectory->addSuffixWayPoint(state, 0.0);
    }
    return res;
  }

  static double turned(const robot_trajectory::RobotTrajectory& trajectory)
  {
    double sum = 0.0;
    for (std::size_t i = 1; i < trajectory.getWayPointCount(); ++i)
      sum += std::abs(trajectory.getWayPoint(i).getVariablePosition(HEADING) -
                      trajectory.getWayPoint(i - 1).getVariablePosition(HEADING));
    return sum;
  }

  static bool parameterize(robot_trajectory::RobotTrajectory& trajectory)
  {
    const std::unordered_map<std::string, double> limits{ { "base/x", LIMIT },
                                                          { "base/y", LIMIT },
                                                          { HEADING, LIMIT },
                                                          { "base_link-arm-joint", LIMIT } };
    return trajectory_processing::TimeOptimalTrajectoryGeneration().computeTimeStamps(trajectory, limits, limits);
  }

  pluginlib::ClassLoader<planning_interface::PlanningResponseAdapter> loader_{
    "moveit_core", "planning_interface::PlanningResponseAdapter"
  };
  const planning_interface::MotionPlanRequest request_;
  moveit::core::RobotModelPtr model_;
  std::shared_ptr<planning_interface::PlanningResponseAdapter> adapter_;
};

TEST_F(UnwrapBaseHeading, TimedPathTurnsTheShortWayAcrossPi)
{
  for (const double sign : { 1.0, -1.0 })
  {
    auto res = path({ 3.0 * sign, 3.1 * sign, -3.1 * sign, -3.0 * sign });
    adapter_->adapt(nullptr, request_, res);
    ASSERT_TRUE(parameterize(*res.trajectory));
    EXPECT_NEAR(turned(*res.trajectory), 2.0 * M_PI - 6.0, 0.01);
    EXPECT_NEAR(std::remainder(res.trajectory->getLastWayPoint().getVariablePosition(HEADING) + 3.0 * sign, 2.0 * M_PI),
                0.0, 1e-6);
  }
}

TEST_F(UnwrapBaseHeading, LeavesAPathWithoutTheBorderAlone)
{
  auto res = path({ -0.5, 0.2, 1.5 });
  adapter_->adapt(nullptr, request_, res);
  EXPECT_DOUBLE_EQ(res.trajectory->getWayPoint(0).getVariablePosition(HEADING), -0.5);
  EXPECT_DOUBLE_EQ(res.trajectory->getWayPoint(1).getVariablePosition(HEADING), 0.2);
  EXPECT_DOUBLE_EQ(res.trajectory->getWayPoint(2).getVariablePosition(HEADING), 1.5);
}

TEST_F(UnwrapBaseHeading, AcceptsAResponseWithoutATrajectory)
{
  planning_interface::MotionPlanResponse res;
  adapter_->adapt(nullptr, request_, res);
  EXPECT_FALSE(res.trajectory);
}
}  // namespace
