// MoveIt planner plugin walkie_hybrid_planner/HybridPlanner (pipeline "MonoPi").
//
// For a joint-space goal, the request goes to the GPU trajectory optimizer (hybrid_optimizer_server,
// service OptimizePath) with the planning scene as boxes and octomap voxels. The optimizer returns up
// to four candidate paths. The plugin rounds their corners (Chaikin), checks each one densely against
// the full planning scene (MoveIt's collision checking, path constraints, workspace box, base spin),
// and returns the first valid one. Everything else goes to the fallback planner (OMPL, RRT-Connect by
// default, with the "ompl" pipeline's own parameters): pose goals, an optimizer that is not running or
// is too slow, no valid candidate, and a repeat of a request the optimizer already answered (a caller
// that rejected the optimizer's path and asks again gets a sampling-based plan, as with a retry).
//
// Parameters (under the pipeline's namespace, e.g. MonoPi.optimizer_service):
//   optimizer_service       /hybrid_optimizer_server/optimize
//   optimizer_timeout       s to wait for the optimizer (default 2.0)
//   fallback_planner        ompl_interface/OMPLPlanner
//   fallback_namespace      ompl  (the parameter namespace the fallback reads: the OMPL pipeline's)
//   validation_resolution   m: dense check step of the fastest-moving point (default 0.015)
//   chaikin_rounds          corner-cutting rounds before the check (default 3; 0 = off)
//   region_margin           m around the start and goal base for octomap voxels (default 1.6)
//   max_voxels              cap on octomap voxels sent (default 40000)
//   repeat_window           s: the same start + goal again within this time goes to the fallback (default 5)
//   spin_check              reject paths that turn the base more than the heading change + pi (default true)
//   start_bounds_tolerance  rad/m: a start state at most this far past a joint limit is clamped onto it (default 0.01)

#include <moveit/collision_detection/collision_matrix.hpp>
#include <moveit/planning_interface/planning_interface.hpp>
#include <moveit/planning_scene/planning_scene.hpp>
#include <moveit/robot_state/conversions.hpp>
#include <moveit/robot_state/robot_state.hpp>
#include <moveit/robot_trajectory/robot_trajectory.hpp>

#include <geometric_shapes/shapes.h>
#include <octomap/OcTree.h>
#include <pluginlib/class_list_macros.hpp>
#include <pluginlib/class_loader.hpp>
#include <rclcpp/rclcpp.hpp>

#include <walkie_hybrid_planner/srv/optimize_path.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <map>
#include <mutex>
#include <sstream>
#include <thread>

namespace walkie_hybrid_planner
{
namespace
{
const rclcpp::Logger LOGGER = rclcpp::get_logger("walkie_hybrid_planner");
constexpr char ALGORITHM[] = "MonoPi";
using OptimizePath = walkie_hybrid_planner::srv::OptimizePath;
using Path = std::vector<std::vector<double>>;

struct Params
{
  std::string service = "/hybrid_optimizer_server/optimize";
  double timeout = 2.0;
  std::string fallback_planner = "ompl_interface/OMPLPlanner";
  std::string fallback_namespace = "ompl";
  double resolution = 0.015;
  int chaikin_rounds = 3;
  double region_margin = 1.6;
  int max_voxels = 40000;
  double repeat_window = 5.0;
  bool spin_check = true;
  double start_bounds_tolerance = 0.01;
};

template <typename T>
T param(const rclcpp::Node::SharedPtr& node, const std::string& ns, const std::string& name, const T& fallback)
{
  const std::string full = ns.empty() ? name : ns + "." + name;
  if (!node->has_parameter(full))
    node->declare_parameter<T>(full, fallback);
  return node->get_parameter(full).get_value<T>();
}

// How far [m] a point on the robot moves per unit of a joint (sets the dense check's steps).
double lever(const std::string& variable)
{
  static const double arm[] = { 0.75, 0.75, 0.55, 0.45, 0.25, 0.2, 0.15 };
  const auto n = variable.size();
  if (variable.rfind("openarm_", 0) == 0 && n > 6 && variable.compare(n - 6, 5, "joint") == 0)
  {
    const int i = variable[n - 1] - '1';
    if (i >= 0 && i < 7)
      return arm[i];
  }
  if (n > 6 && variable.compare(n - 6, 6, "/theta") == 0)
    return 0.9;
  return 1.0;
}

Path chaikin(const Path& path, int rounds)
{
  Path p = path;
  for (int r = 0; r < rounds && p.size() >= 3; ++r)
  {
    Path out{ p.front() };
    for (std::size_t i = 0; i + 1 < p.size(); ++i)
    {
      std::vector<double> a(p[i].size()), b(p[i].size());
      for (std::size_t j = 0; j < a.size(); ++j)
      {
        a[j] = 0.75 * p[i][j] + 0.25 * p[i + 1][j];
        b[j] = 0.25 * p[i][j] + 0.75 * p[i + 1][j];
      }
      if (i > 0)
        out.push_back(a);
      if (i + 2 < p.size())
        out.push_back(b);
    }
    out.push_back(p.back());
    p = std::move(out);
  }
  return p;
}

double wrap(double a)
{
  return std::atan2(std::sin(a), std::cos(a));
}

bool isHeading(const std::string& v)
{
  return v.size() > 6 && v.compare(v.size() - 6, 6, "/theta") == 0;
}
}  // namespace

// State shared by the manager and its contexts.
struct Shared
{
  Params params;
  moveit::core::RobotModelConstPtr model;
  std::string robot_description;
  rclcpp::Node::SharedPtr client_node;
  rclcpp::Client<OptimizePath>::SharedPtr client;
  std::shared_ptr<rclcpp::executors::SingleThreadedExecutor> executor;
  std::thread spin_thread;
  std::shared_ptr<pluginlib::ClassLoader<planning_interface::PlannerManager>> loader;
  planning_interface::PlannerManagerPtr fallback;
  std::mutex repeat_mutex;
  std::string last_key;
  std::chrono::steady_clock::time_point last_time;

  ~Shared()
  {
    if (executor)
      executor->cancel();
    if (spin_thread.joinable())
      spin_thread.join();
  }
};

class HybridContext : public planning_interface::PlanningContext
{
public:
  HybridContext(const std::string& group, std::shared_ptr<Shared> shared)
    : planning_interface::PlanningContext(ALGORITHM, group), shared_(std::move(shared))
  {
  }

  void solve(planning_interface::MotionPlanResponse& res) override
  {
    const auto t0 = std::chrono::steady_clock::now();
    terminated_ = false;
    std::string why;
    if (optimize(res, why))
    {
      res.planning_time = seconds(t0);
      RCLCPP_INFO(LOGGER, "%s: optimizer path in %.3f s (%s)", group_.c_str(), res.planning_time, stage_.c_str());
      return;
    }
    RCLCPP_INFO(LOGGER, "%s: %s -> fallback %s", group_.c_str(), why.c_str(), shared_->params.fallback_planner.c_str());
    fallback(res, seconds(t0));
  }

  void solve(planning_interface::MotionPlanDetailedResponse& res) override
  {
    planning_interface::MotionPlanResponse r;
    solve(r);
    res.error_code = r.error_code;
    res.planner_id = r.planner_id;
    if (r.trajectory)
    {
      res.trajectory.push_back(r.trajectory);
      res.description.push_back("plan");
      res.processing_time.push_back(r.planning_time);
    }
  }

  bool terminate() override
  {
    terminated_ = true;
    std::lock_guard<std::mutex> lock(fallback_mutex_);
    if (fallback_context_)
      return fallback_context_->terminate();
    return true;
  }

  void clear() override
  {
  }

private:
  static double seconds(std::chrono::steady_clock::time_point t0)
  {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }

  // True with res filled when the optimizer's path is valid; otherwise why says what happened.
  bool optimize(planning_interface::MotionPlanResponse& res, std::string& why)
  {
    const auto& p = shared_->params;
    const auto* jmg = shared_->model->getJointModelGroup(group_);
    if (!jmg)
    {
      why = "unknown group";
      return false;
    }
    // joint-space goal only (the first goal constraint set, joints only)
    if (request_.goal_constraints.empty() || request_.goal_constraints[0].joint_constraints.empty() ||
        !request_.goal_constraints[0].position_constraints.empty() ||
        !request_.goal_constraints[0].orientation_constraints.empty())
    {
      why = "not a joint goal";
      return false;
    }
    if (!shared_->client->service_is_ready())
    {
      why = "optimizer not running (" + p.service + ")";
      return false;
    }

    moveit::core::RobotState start = planning_scene_->getCurrentState();
    moveit::core::robotStateMsgToRobotState(planning_scene_->getTransforms(), request_.start_state, start);
    start.update();
    moveit::core::RobotState goal = start;
    for (const auto& jc : request_.goal_constraints[0].joint_constraints)
    {
      const auto& vars = shared_->model->getVariableNames();
      if (std::find(vars.begin(), vars.end(), jc.joint_name) == vars.end())
      {
        why = "goal joint " + jc.joint_name + " unknown";
        return false;
      }
      goal.setVariablePosition(jc.joint_name, jc.position);
    }
    goal.update();
    const std::vector<std::string>& names = jmg->getVariableNames();
    std::vector<double> q_start, q_goal;
    start.copyJointGroupPositions(jmg, q_start);
    goal.copyJointGroupPositions(jmg, q_goal);

    // a repeat of the last optimized request goes to the fallback
    std::ostringstream key;
    key.precision(4);
    key << group_;
    for (double v : q_start)
      key << ' ' << std::fixed << v;
    for (double v : q_goal)
      key << ' ' << std::fixed << v;
    {
      std::lock_guard<std::mutex> lock(shared_->repeat_mutex);
      const auto now = std::chrono::steady_clock::now();
      if (key.str() == shared_->last_key &&
          std::chrono::duration<double>(now - shared_->last_time).count() < p.repeat_window)
      {
        why = "repeat of the last optimized request";
        shared_->last_time = now;
        return false;
      }
      shared_->last_key = key.str();
      shared_->last_time = now;
    }

    auto req = std::make_shared<OptimizePath::Request>();
    req->robot_description = shared_->robot_description;
    req->group_name = group_;
    req->joint_names = names;
    req->goal_positions = q_goal;
    req->state_names = shared_->model->getVariableNames();
    req->state_positions.assign(start.getVariablePositions(),
                                start.getVariablePositions() + shared_->model->getVariableCount());
    const auto& ws = request_.workspace_parameters;
    if (ws.max_corner.x > ws.min_corner.x && ws.max_corner.y > ws.min_corner.y)
    {
      req->workspace_min = { ws.min_corner.x, ws.min_corner.y };
      req->workspace_max = { ws.max_corner.x, ws.max_corner.y };
    }
    req->timeout = p.timeout;
    fillScene(*req, start, goal);

    auto future = shared_->client->async_send_request(req);
    if (future.wait_for(std::chrono::duration<double>(p.timeout)) != std::future_status::ready)
    {
      shared_->client->remove_pending_request(future);
      why = "optimizer timed out";
      return false;
    }
    const auto resp = future.get();
    if (!resp->success)
    {
      why = "optimizer: " + resp->message;
      return false;
    }
    stage_ = resp->stage;
    const std::size_t n = names.size();
    std::size_t offset = 0;
    int k = 0;
    for (const uint32_t len : resp->candidate_lengths)
    {
      if (terminated_)
      {
        why = "terminated";
        return false;
      }
      Path path(len, std::vector<double>(n));
      for (uint32_t i = 0; i < len; ++i)
        for (std::size_t j = 0; j < n; ++j)
          path[i][j] = resp->positions[offset + i * n + j];
      offset += len * n;
      std::vector<double> end = q_goal;
      for (std::size_t j = 0; j < n; ++j)
        if (isHeading(names[j]))  // the optimizer's path is unwrapped: end on its turn, not a full turn away
          end[j] = path.back()[j] + wrap(q_goal[j] - path.back()[j]);
      path.front() = q_start;
      path.back() = end;
      for (int rounds = p.chaikin_rounds; rounds >= 0; --rounds)
      {
        const Path curve = rounds > 0 ? chaikin(path, rounds) : path;
        std::string reason;
        if (valid(curve, start, jmg, reason))
        {
          res.trajectory = std::make_shared<robot_trajectory::RobotTrajectory>(shared_->model, jmg);
          moveit::core::RobotState s = start;
          for (const auto& q : curve)
          {
            std::vector<double> qw = q;
            for (std::size_t j = 0; j < names.size(); ++j)
              if (isHeading(names[j]))
                qw[j] = wrap(qw[j]);  // planar base heading back into [-pi, pi]
            s.setJointGroupPositions(jmg, qw);
            s.update();
            res.trajectory->addSuffixWayPoint(s, 0.0);
          }
          moveit::core::robotStateToRobotStateMsg(start, res.start_state);
          res.error_code = moveit::core::MoveItErrorCode::SUCCESS;
          res.planner_id = ALGORITHM;
          stage_ += ", candidate " + std::to_string(k) + ", " + std::to_string(rounds) + " Chaikin rounds";
          return true;
        }
        if (rounds == 0)
          RCLCPP_DEBUG(LOGGER, "candidate %d rejected: %s", k, reason.c_str());
      }
      ++k;
    }
    why = "no valid optimizer path (" + std::to_string(k) + " candidates, " + resp->stage + ")";
    return false;
  }

  // The planning scene's world as boxes and octomap voxels, and the allowed collision matrix's object-link pairs.
  void fillScene(OptimizePath::Request& req, const moveit::core::RobotState& start,
                 const moveit::core::RobotState& goal) const
  {
    const auto& p = shared_->params;
    const auto& model = *shared_->model;
    const std::string base = model.hasLinkModel("base_footprint") ? "base_footprint" : model.getRootLinkName();
    const Eigen::Vector3d a = start.getGlobalLinkTransform(base).translation();
    const Eigen::Vector3d b = goal.getGlobalLinkTransform(base).translation();
    const Eigen::Vector3d lo(std::min(a.x(), b.x()) - p.region_margin, std::min(a.y(), b.y()) - p.region_margin, -0.1);
    const Eigen::Vector3d hi(std::max(a.x(), b.x()) + p.region_margin, std::max(a.y(), b.y()) + p.region_margin, 2.5);

    const auto& world = planning_scene_->getWorld();
    const auto& acm = planning_scene_->getAllowedCollisionMatrix();
    const auto& links = model.getLinkModelNamesWithCollisionGeometry();
    for (const std::string& id : world->getObjectIds())
    {
      const auto obj = world->getObject(id);
      if (!obj)
        continue;
      const uint32_t index = req.object_ids.size();
      req.object_ids.push_back(id);
      for (const std::string& link : links)
      {
        collision_detection::AllowedCollision::Type type;
        if (acm.getAllowedCollision(id, link, type) && type == collision_detection::AllowedCollision::ALWAYS)
        {
          req.allowed_object.push_back(index);
          req.allowed_link.push_back(link);
        }
      }
      for (std::size_t i = 0; i < obj->shapes_.size(); ++i)
      {
        const shapes::ShapeConstPtr& shape = obj->shapes_[i];
        const Eigen::Isometry3d& pose = obj->global_shape_poses_[i];
        Eigen::Vector3d size(0, 0, 0), center(0, 0, 0);
        switch (shape->type)
        {
          case shapes::BOX:
          {
            const auto* s = static_cast<const shapes::Box*>(shape.get());
            size = Eigen::Vector3d(s->size[0], s->size[1], s->size[2]);
            break;
          }
          case shapes::SPHERE:
          {
            const double d = 2 * static_cast<const shapes::Sphere*>(shape.get())->radius;
            size = Eigen::Vector3d(d, d, d);
            break;
          }
          case shapes::CYLINDER:
          {
            const auto* s = static_cast<const shapes::Cylinder*>(shape.get());
            size = Eigen::Vector3d(2 * s->radius, 2 * s->radius, s->length);
            break;
          }
          case shapes::CONE:
          {
            const auto* s = static_cast<const shapes::Cone*>(shape.get());
            size = Eigen::Vector3d(2 * s->radius, 2 * s->radius, s->length);
            break;
          }
          case shapes::MESH:
          {
            const auto* s = static_cast<const shapes::Mesh*>(shape.get());
            if (s->vertex_count == 0)
              continue;
            Eigen::Vector3d mn = Eigen::Vector3d::Constant(1e9), mx = Eigen::Vector3d::Constant(-1e9);
            for (unsigned v = 0; v < s->vertex_count; ++v)
            {
              const Eigen::Vector3d x(s->vertices[3 * v], s->vertices[3 * v + 1], s->vertices[3 * v + 2]);
              mn = mn.cwiseMin(x);
              mx = mx.cwiseMax(x);
            }
            size = mx - mn;
            center = 0.5 * (mx + mn);
            break;
          }
          case shapes::OCTREE:
          {
            addVoxels(req, index, *static_cast<const shapes::OcTree*>(shape.get())->octree, pose, lo, hi);
            continue;
          }
          default:
            continue;
        }
        const Eigen::Isometry3d box = pose * Eigen::Translation3d(center);
        geometry_msgs::msg::Pose msg;
        msg.position.x = box.translation().x();
        msg.position.y = box.translation().y();
        msg.position.z = box.translation().z();
        const Eigen::Quaterniond q(box.rotation());
        msg.orientation.x = q.x();
        msg.orientation.y = q.y();
        msg.orientation.z = q.z();
        msg.orientation.w = q.w();
        geometry_msgs::msg::Vector3 sz;
        sz.x = size.x();
        sz.y = size.y();
        sz.z = size.z();
        req.box_object.push_back(index);
        req.box_poses.push_back(msg);
        req.box_sizes.push_back(sz);
      }
    }
  }

  void addVoxels(OptimizePath::Request& req, uint32_t index, const octomap::OcTree& tree,
                 const Eigen::Isometry3d& pose, const Eigen::Vector3d& lo, const Eigen::Vector3d& hi) const
  {
    // the region in the octree's frame (bounding box of the region's corners)
    const Eigen::Isometry3d inv = pose.inverse();
    Eigen::Vector3d mn = Eigen::Vector3d::Constant(1e9), mx = Eigen::Vector3d::Constant(-1e9);
    for (int c = 0; c < 8; ++c)
    {
      const Eigen::Vector3d corner((c & 1) ? hi.x() : lo.x(), (c & 2) ? hi.y() : lo.y(), (c & 4) ? hi.z() : lo.z());
      const Eigen::Vector3d x = inv * corner;
      mn = mn.cwiseMin(x);
      mx = mx.cwiseMax(x);
    }
    const std::size_t cap = static_cast<std::size_t>(shared_->params.max_voxels);
    std::size_t n = 0;
    for (auto it = tree.begin_leafs_bbx(octomap::point3d(mn.x(), mn.y(), mn.z()),
                                        octomap::point3d(mx.x(), mx.y(), mx.z()));
         it != tree.end_leafs_bbx(); ++it)
    {
      if (!tree.isNodeOccupied(*it))
        continue;
      if (n >= cap)
      {
        RCLCPP_WARN_THROTTLE(LOGGER, *shared_->client_node->get_clock(), 5000,
                             "more than %zu octomap voxels in the planning region; the rest are left out", cap);
        break;
      }
      const Eigen::Vector3d x = pose * Eigen::Vector3d(it.getX(), it.getY(), it.getZ());
      req.voxel_object.push_back(index);
      req.voxel_centers.push_back(static_cast<float>(x.x()));
      req.voxel_centers.push_back(static_cast<float>(x.y()));
      req.voxel_centers.push_back(static_cast<float>(x.z()));
      req.voxel_sizes.push_back(static_cast<float>(it.getSize()));
      ++n;
    }
  }

  // Dense check of a path of group positions: collisions and path constraints (MoveIt), joint bounds,
  // the workspace box and the base spin.
  bool valid(const Path& path, const moveit::core::RobotState& start, const moveit::core::JointModelGroup* jmg,
             std::string& reason) const
  {
    const auto& p = shared_->params;
    const std::vector<std::string>& names = jmg->getVariableNames();
    std::vector<double> levers(names.size());
    int ix = -1, iy = -1, ith = -1;
    for (std::size_t j = 0; j < names.size(); ++j)
    {
      levers[j] = lever(names[j]);
      const auto& v = names[j];
      if (v.size() > 2 && v.compare(v.size() - 2, 2, "/x") == 0)
        ix = j;
      else if (v.size() > 2 && v.compare(v.size() - 2, 2, "/y") == 0)
        iy = j;
      else if (isHeading(v))
        ith = j;
    }
    if (ith >= 0 && p.spin_check)
    {
      double turned = 0;
      for (std::size_t i = 1; i < path.size(); ++i)
        turned += std::abs(wrap(path[i][ith] - path[i - 1][ith]));
      if (turned > std::abs(wrap(path.back()[ith] - path.front()[ith])) + M_PI)
      {
        reason = "base spins";
        return false;
      }
    }
    const auto& ws = request_.workspace_parameters;
    const bool box = ix >= 0 && iy >= 0 && ws.max_corner.x > ws.min_corner.x && ws.max_corner.y > ws.min_corner.y;
    moveit::core::RobotState s = start;
    std::vector<double> q(names.size());
    for (std::size_t i = 0; i < path.size(); ++i)
    {
      const std::size_t steps = [&] {
        if (i == 0)
          return std::size_t(1);
        double m = 0;
        for (std::size_t j = 0; j < names.size(); ++j)
          m = std::max(m, std::abs(path[i][j] - path[i - 1][j]) * levers[j]);
        return std::max<std::size_t>(1, static_cast<std::size_t>(std::ceil(m / p.resolution)));
      }();
      for (std::size_t k = 1; k <= steps; ++k)
      {
        if (terminated_)
        {
          reason = "terminated";
          return false;
        }
        const double t = i == 0 ? 1.0 : static_cast<double>(k) / steps;
        for (std::size_t j = 0; j < names.size(); ++j)
          q[j] = i == 0 ? path[0][j] : path[i - 1][j] + t * (path[i][j] - path[i - 1][j]);
        if (box && (q[ix] < ws.min_corner.x || q[ix] > ws.max_corner.x || q[iy] < ws.min_corner.y ||
                    q[iy] > ws.max_corner.y))
        {
          reason = "base leaves the workspace box";
          return false;
        }
        if (ith >= 0)
          q[ith] = wrap(q[ith]);  // the optimizer unwraps the heading; MoveIt keeps it in [-pi, pi]
        s.setJointGroupPositions(jmg, q);
        s.update();
        if (!s.satisfiesBounds(jmg))
        {
          reason = "joint bounds";
          return false;
        }
        if (!planning_scene_->isStateValid(s, request_.path_constraints, group_))
        {
          reason = "collision or path constraint at waypoint " + std::to_string(i);
          return false;
        }
      }
    }
    return true;
  }

  void fallback(planning_interface::MotionPlanResponse& res, double elapsed)
  {
    planning_interface::MotionPlanRequest req = request_;
    if (req.planner_id == ALGORITHM)
      req.planner_id.clear();
    req.allowed_planning_time = std::max(1.0, request_.allowed_planning_time - elapsed);
    moveit_msgs::msg::MoveItErrorCodes ec;
    auto ctx = shared_->fallback->getPlanningContext(planning_scene_, req, ec);
    if (!ctx)
    {
      res.error_code = ec;
      return;
    }
    {
      std::lock_guard<std::mutex> lock(fallback_mutex_);
      fallback_context_ = ctx;
    }
    if (!terminated_)
      ctx->solve(res);
    {
      std::lock_guard<std::mutex> lock(fallback_mutex_);
      fallback_context_.reset();
    }
    res.planning_time += elapsed;
  }

  std::shared_ptr<Shared> shared_;
  std::string stage_;
  std::atomic<bool> terminated_{ false };
  std::mutex fallback_mutex_;
  planning_interface::PlanningContextPtr fallback_context_;
};

class HybridPlannerManager : public planning_interface::PlannerManager
{
public:
  bool initialize(const moveit::core::RobotModelConstPtr& model, const rclcpp::Node::SharedPtr& node,
                  const std::string& parameter_namespace) override
  {
    shared_ = std::make_shared<Shared>();
    auto& p = shared_->params;
    const std::string& ns = parameter_namespace;
    p.service = param<std::string>(node, ns, "optimizer_service", p.service);
    p.timeout = param<double>(node, ns, "optimizer_timeout", p.timeout);
    p.fallback_planner = param<std::string>(node, ns, "fallback_planner", p.fallback_planner);
    p.fallback_namespace = param<std::string>(node, ns, "fallback_namespace", p.fallback_namespace);
    p.resolution = param<double>(node, ns, "validation_resolution", p.resolution);
    p.chaikin_rounds = static_cast<int>(param<int64_t>(node, ns, "chaikin_rounds", p.chaikin_rounds));
    p.region_margin = param<double>(node, ns, "region_margin", p.region_margin);
    p.max_voxels = static_cast<int>(param<int64_t>(node, ns, "max_voxels", p.max_voxels));
    p.repeat_window = param<double>(node, ns, "repeat_window", p.repeat_window);
    p.spin_check = param<bool>(node, ns, "spin_check", p.spin_check);
    p.start_bounds_tolerance = param<double>(node, ns, "start_bounds_tolerance", p.start_bounds_tolerance);
    shared_->model = model;
    if (node->has_parameter("robot_description"))
      shared_->robot_description = node->get_parameter("robot_description").as_string();

    try
    {
      shared_->loader = std::make_shared<pluginlib::ClassLoader<planning_interface::PlannerManager>>(
          "moveit_core", "planning_interface::PlannerManager");
      shared_->fallback = shared_->loader->createUniqueInstance(p.fallback_planner);
    }
    catch (const pluginlib::PluginlibException& e)
    {
      RCLCPP_ERROR(LOGGER, "cannot load the fallback planner %s: %s", p.fallback_planner.c_str(), e.what());
      return false;
    }
    if (!shared_->fallback->initialize(model, node, p.fallback_namespace))
    {
      RCLCPP_ERROR(LOGGER, "the fallback planner %s did not initialize", p.fallback_planner.c_str());
      return false;
    }

    // own node and executor: solve() blocks on the service response
    shared_->client_node = rclcpp::Node::make_shared(
        "walkie_hybrid_planner_client",
        rclcpp::NodeOptions().start_parameter_services(false).start_parameter_event_publisher(false));
    shared_->client = shared_->client_node->create_client<OptimizePath>(p.service);
    shared_->executor = std::make_shared<rclcpp::executors::SingleThreadedExecutor>();
    shared_->executor->add_node(shared_->client_node);
    shared_->spin_thread = std::thread([exec = shared_->executor] { exec->spin(); });

    RCLCPP_INFO(LOGGER, "optimizer %s (timeout %.1f s), fallback %s (parameters '%s')", p.service.c_str(), p.timeout,
                p.fallback_planner.c_str(), p.fallback_namespace.c_str());
    return true;
  }

  std::string getDescription() const override
  {
    return "MonoPi: GPU trajectory optimizer, then " + shared_->fallback->getDescription();
  }

  void getPlanningAlgorithms(std::vector<std::string>& algs) const override
  {
    shared_->fallback->getPlanningAlgorithms(algs);
    algs.insert(algs.begin(), ALGORITHM);
  }

  void setPlannerConfigurations(const planning_interface::PlannerConfigurationMap& pcs) override
  {
    shared_->fallback->setPlannerConfigurations(pcs);
    planning_interface::PlannerManager::setPlannerConfigurations(pcs);
  }

  planning_interface::PlanningContextPtr getPlanningContext(const planning_scene::PlanningSceneConstPtr& planning_scene,
                                                            const planning_interface::MotionPlanRequest& req,
                                                            moveit_msgs::msg::MoveItErrorCodes& error_code) const override
  {
    if (!shared_->model->hasJointModelGroup(req.group_name))
    {
      error_code.val = moveit_msgs::msg::MoveItErrorCodes::INVALID_GROUP_NAME;
      return nullptr;
    }
    auto ctx = std::make_shared<HybridContext>(req.group_name, shared_);
    ctx->setPlanningScene(planning_scene);
    ctx->setMotionPlanRequest(clampStart(planning_scene, req));
    error_code.val = moveit_msgs::msg::MoveItErrorCodes::SUCCESS;
    return ctx;
  }

  // Joints settle slightly past a limit after a goal on that limit (sim and real: up to ~1e-3 rad). OMPL then
  // rejects the start state ("invalid bounds") on every later request, and Jazzy's CheckStartStateBounds
  // adapter only reports it. A start state at most start_bounds_tolerance outside is clamped onto the limit.
  planning_interface::MotionPlanRequest clampStart(const planning_scene::PlanningSceneConstPtr& scene,
                                                   const planning_interface::MotionPlanRequest& req) const
  {
    moveit::core::RobotState start = scene->getCurrentState();
    moveit::core::robotStateMsgToRobotState(scene->getTransforms(), req.start_state, start);
    std::vector<std::string> clamped;
    for (const moveit::core::JointModel* jm : shared_->model->getActiveJointModels())
    {
      if (jm->getVariableCount() != 1 || start.satisfiesBounds(jm))
        continue;
      if (!start.satisfiesBounds(jm, shared_->params.start_bounds_tolerance))
        return req;  // really out of bounds: leave it to the planners to report
      start.enforceBounds(jm);
      clamped.push_back(jm->getName());
    }
    if (clamped.empty())
      return req;
    std::ostringstream names;
    for (const auto& n : clamped)
      names << " " << n;
    RCLCPP_INFO(LOGGER, "start state clamped onto the joint limits:%s", names.str().c_str());
    planning_interface::MotionPlanRequest out = req;
    start.update();
    moveit::core::robotStateToRobotStateMsg(start, out.start_state);
    return out;
  }

  bool canServiceRequest(const planning_interface::MotionPlanRequest& req) const override
  {
    return shared_->fallback->canServiceRequest(req);
  }

private:
  std::shared_ptr<Shared> shared_;
};
}  // namespace walkie_hybrid_planner

PLUGINLIB_EXPORT_CLASS(walkie_hybrid_planner::HybridPlannerManager, planning_interface::PlannerManager)
