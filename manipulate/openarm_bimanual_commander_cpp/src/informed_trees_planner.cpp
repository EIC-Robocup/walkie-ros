// MoveIt's OMPL planner plugin plus OMPL's informed tree planners and AORRTC.
//
// MoveIt 2.12.4's PlanningContextManager registers no allocator for BIT*, ABIT*,
// AIT*, EIT* or AORRTC, so a planner config of type geometric::BITstar fails with
// "Unknown planner". This plugin builds the same OMPLInterface as
// ompl_interface/OMPLPlanner and registers those five types with it. Every other
// planner, and every OMPL parameter of ompl_planning.yaml, works as with
// ompl_interface/OMPLPlanner.

#include <memory>
#include <string>
#include <vector>

#include <moveit/ompl_interface/ompl_interface.hpp>
#include <moveit/planning_interface/planning_interface.hpp>
#include <moveit/planning_scene/planning_scene.hpp>
#include <moveit/utils/logger.hpp>
#include <ompl/geometric/planners/informedtrees/ABITstar.h>
#include <ompl/geometric/planners/informedtrees/AITstar.h>
#include <ompl/geometric/planners/informedtrees/BITstar.h>
#include <ompl/geometric/planners/informedtrees/EITstar.h>
#include <ompl/geometric/planners/rrt/AORRTC.h>
#include <ompl/util/Console.h>
#include <pluginlib/class_list_macros.hpp>

namespace openarm_bimanual_commander_cpp
{
namespace
{
rclcpp::Logger logger()
{
  return moveit::getLogger("openarm_bimanual_commander_cpp.informed_trees_planner");
}

// OMPL's info and debug messages go to debug, as in ompl_interface/OMPLPlanner.
class OmplOutputHandler : public ompl::msg::OutputHandler
{
public:
  void log(const std::string& text, ompl::msg::LogLevel level, const char* filename, int line) override
  {
    switch (level)
    {
      case ompl::msg::LOG_DEV2:
      case ompl::msg::LOG_DEV1:
      case ompl::msg::LOG_DEBUG:
      case ompl::msg::LOG_INFO:
        RCLCPP_DEBUG(logger(), "%s:%i - %s", filename, line, text.c_str());
        break;
      case ompl::msg::LOG_WARN:
        RCLCPP_WARN(logger(), "%s:%i - %s", filename, line, text.c_str());
        break;
      case ompl::msg::LOG_ERROR:
        RCLCPP_ERROR(logger(), "%s:%i - %s", filename, line, text.c_str());
        break;
      case ompl::msg::LOG_NONE:
      default:
        break;
    }
  }
};

// What MoveIt's own allocator does for a single-query planner: construct it, name
// it after the planner config, and apply that config's parameters. Parameters the
// planner does not declare are ignored, as with the built-in planners.
template <typename Planner>
ompl_interface::ConfiguredPlannerAllocator single_query_allocator()
{
  return [](const ompl::base::SpaceInformationPtr& si, const std::string& name,
            const ompl_interface::ModelBasedPlanningContextSpecification& spec) -> ompl::base::PlannerPtr {
    auto planner = std::make_shared<Planner>(si);
    if (!name.empty())
    {
      planner->setName(name);
    }
    planner->params().setParams(spec.config_, true);
    return planner;
  };
}
}  // namespace

class InformedTreesPlanner : public planning_interface::PlannerManager
{
public:
  InformedTreesPlanner() : output_handler_(std::make_shared<OmplOutputHandler>())
  {
    ompl::msg::useOutputHandler(output_handler_.get());
  }

  // OMPL keeps a raw pointer to the handler, and its planners can still log while
  // OMPLInterface is destroyed. So the interface goes first, and the handler is
  // handed back before it is freed, unless something has replaced it since.
  ~InformedTreesPlanner() override
  {
    ompl_interface_.reset();
    if (ompl::msg::getOutputHandler() == output_handler_.get())
    {
      ompl::msg::restorePreviousOutputHandler();
    }
  }

  bool initialize(const moveit::core::RobotModelConstPtr& model, const rclcpp::Node::SharedPtr& node,
                  const std::string& parameter_namespace) override
  {
    ompl_interface_ = std::make_unique<ompl_interface::OMPLInterface>(model, node, parameter_namespace);
    auto& contexts = ompl_interface_->getPlanningContextManager();
    contexts.registerPlannerAllocator("geometric::BITstar", single_query_allocator<ompl::geometric::BITstar>());
    contexts.registerPlannerAllocator("geometric::ABITstar", single_query_allocator<ompl::geometric::ABITstar>());
    contexts.registerPlannerAllocator("geometric::AITstar", single_query_allocator<ompl::geometric::AITstar>());
    contexts.registerPlannerAllocator("geometric::EITstar", single_query_allocator<ompl::geometric::EITstar>());
    contexts.registerPlannerAllocator("geometric::AORRTC", single_query_allocator<ompl::geometric::AORRTC>());
    setPlannerConfigurations(ompl_interface_->getPlannerConfigurations());
    return true;
  }

  bool canServiceRequest(const moveit_msgs::msg::MotionPlanRequest& req) const override
  {
    return req.trajectory_constraints.constraints.empty();
  }

  std::string getDescription() const override
  {
    return "OMPL";
  }

  void getPlanningAlgorithms(std::vector<std::string>& algs) const override
  {
    algs.clear();
    for (const auto& [name, config] : ompl_interface_->getPlannerConfigurations())
    {
      algs.push_back(name);
    }
  }

  void setPlannerConfigurations(const planning_interface::PlannerConfigurationMap& pconfig) override
  {
    // OMPLInterface adds a default config per group, so read the configs back.
    ompl_interface_->setPlannerConfigurations(pconfig);
    PlannerManager::setPlannerConfigurations(ompl_interface_->getPlannerConfigurations());
  }

  planning_interface::PlanningContextPtr getPlanningContext(const planning_scene::PlanningSceneConstPtr& planning_scene,
                                                            const planning_interface::MotionPlanRequest& req,
                                                            moveit_msgs::msg::MoveItErrorCodes& error_code) const override
  {
    return ompl_interface_->getPlanningContext(planning_scene, req, error_code);
  }

private:
  // Declared first so that it outlives the interface even without the destructor.
  std::shared_ptr<ompl::msg::OutputHandler> output_handler_;
  std::unique_ptr<ompl_interface::OMPLInterface> ompl_interface_;
};
}  // namespace openarm_bimanual_commander_cpp

PLUGINLIB_EXPORT_CLASS(openarm_bimanual_commander_cpp::InformedTreesPlanner, planning_interface::PlannerManager)
