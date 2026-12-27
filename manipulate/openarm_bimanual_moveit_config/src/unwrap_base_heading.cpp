// Planning response adapter: makes the heading of planar joints continuous along a path.
//
// MoveIt keeps the heading of a planar joint (the base, virtual_joint) in [-pi, pi], and the planners turn the
// short way across that border. AddTimeOptimalParameterization, however, interpolates the plain numbers: a step
// from 3.1 to -3.1 rad becomes almost a full turn the other way, which the base then drives. (RobotTrajectory::
// unwind(), which it calls, handles continuous revolute joints only.) List this adapter before it.

#include <cmath>
#include <string>

#include <moveit/planning_interface/planning_response_adapter.hpp>
#include <moveit/robot_trajectory/robot_trajectory.hpp>
#include <pluginlib/class_list_macros.hpp>

namespace openarm_bimanual_moveit_config
{
class UnwrapBaseHeading : public planning_interface::PlanningResponseAdapter
{
public:
  std::string getDescription() const override
  {
    return "UnwrapBaseHeading";
  }

  void adapt(const planning_scene::PlanningSceneConstPtr& /*planning_scene*/,
             const planning_interface::MotionPlanRequest& /*req*/,
             planning_interface::MotionPlanResponse& res) const override
  {
    if (!res.trajectory)
      return;
    robot_trajectory::RobotTrajectory& path = *res.trajectory;
    for (const moveit::core::JointModel* joint : path.getRobotModel()->getJointModels())
    {
      if (joint->getType() != moveit::core::JointModel::PLANAR)
        continue;
      const std::size_t heading = joint->getFirstVariableIndex() + 2;      // x, y, theta
      for (std::size_t i = 1; i < path.getWayPointCount(); ++i)
      {
        const double previous = path.getWayPoint(i - 1).getVariablePosition(heading);
        moveit::core::RobotState& state = *path.getWayPointPtr(i);
        state.setVariablePosition(heading,
                                  previous + std::remainder(state.getVariablePosition(heading) - previous, 2.0 * M_PI));
        state.update();
      }
    }
  }
};
}  // namespace openarm_bimanual_moveit_config

PLUGINLIB_EXPORT_CLASS(openarm_bimanual_moveit_config::UnwrapBaseHeading, planning_interface::PlanningResponseAdapter)
