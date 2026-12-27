"""
monopi_ik_server: the goal IK of the MonoPi pipeline as a ROS service, for the commander and other callers.

    pixi run ros2 launch walkie_ik ik_server.launch.py

Service ~/solve (walkie_hybrid_planner/srv/SolveIK; default name /monopi_ik/solve): hand poses -> a goal
configuration of a MoveIt group (GoalIK: null-space DLS, then two plainer DLS solvers). The start is the robot
now (/joint_states; for whole_body also TF map_frame -> base_footprint). The IK itself knows no collisions, so
with check_validity every reached goal is checked with move_group's /check_state_validity (self-collision, the
planning scene, the octomap); a goal in collision is solved again from the arms' rest pose and from home, and if
all of them collide the answer is success = false with the contacts. With a reach_margin, a goal from which the
hands cannot go on that far (GoalIK.reach_on) is solved again in the same way, and a driven base first comes
closer (GoalIK.settle); if no goal has the margin, the answer is the one with the most reach. Plan to the result
with MoveIt (pipeline MonoPi).

Parameters: model (MJCF of walkie_description, default mujoco/scene.xml), map_frame (map), base_joint
(virtual_joint, the planar joint of group whole_body), joint_state_timeout (s, 1.0: older joint states fail),
check_validity (true), validity_timeout (s, 1.0; no answer: the goal is returned unchecked, with a warning).
"""
import math
import os
import threading
import time

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from geometry_msgs.msg import Transform
from moveit_msgs.msg import RobotState
from moveit_msgs.srv import GetStateValidity
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import JointState
from tf2_ros import Buffer, TransformException, TransformListener

from .full_body_ik import ARM_REST_POSE
from .goal_ik import GROUPS, GoalIK
from .walkie_model import ARM_JOINTS, WALKIE_JOINTS, WalkieModel

BASE_FRAME = "base_footprint"
REACH_SEARCH_TIME = 1.0         # s: with a valid goal found, look no longer than this for one with more reach
SEARCH_TIME = 2.0               # s: try no other goal after this
CHECK_TIME = 2.5                # s: wait no longer than this for a collision check. The commander waits 3 s in all
THREADS = 3                     # one solve, and the callbacks it waits for


def _matrix(q, t):
    norm = math.hypot(q.x, q.y, q.z, q.w)
    if not 1e-3 < norm < math.inf:
        raise RuntimeError(f"orientation (x={q.x}, y={q.y}, z={q.z}, w={q.w}) is not a rotation")
    x, y, z, w = q.x / norm, q.y / norm, q.z / norm, q.w / norm
    T = np.eye(4)
    T[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                 [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                 [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
    T[:3, 3] = t.x, t.y, t.z
    return T


class IKServer(Node):
    def __init__(self):
        super().__init__("monopi_ik")
        model = self.declare_parameter(
            "model", os.path.join(get_package_share_directory("walkie_description"), "mujoco", "scene.xml")).value
        self.map_frame = self.declare_parameter("map_frame", "map").value
        base_joint = self.declare_parameter("base_joint", "virtual_joint").value
        self.js_timeout = self.declare_parameter("joint_state_timeout", 1.0).value
        self.check_validity = self.declare_parameter("check_validity", True).value
        self.validity_timeout = self.declare_parameter("validity_timeout", 1.0).value
        self.goal = GoalIK(WalkieModel(model), base_joint)
        self.js, self.js_stamp = {}, None
        cb = ReentrantCallbackGroup()
        self.tf = Buffer()
        TransformListener(self.tf, self)
        self.create_subscription(JointState, "/joint_states", self._on_js, 20, callback_group=cb)
        self.validity = self.create_client(GetStateValidity, "/check_state_validity", callback_group=cb)
        from walkie_hybrid_planner.srv import SolveIK
        # One request at a time, and the others wait outside the executor: a solve waits for the answer of
        # /check_state_validity, which needs a free thread.
        self.create_service(SolveIK, "~/solve", self._on_solve, callback_group=MutuallyExclusiveCallbackGroup())
        self.get_logger().info(f"ready: {self.resolve_service_name('~/solve')} (model {model})")

    def _on_js(self, msg):
        self.js.update(zip(msg.name, msg.position))
        self.js_stamp = time.monotonic()

    def _state(self, with_base):
        if self.js_stamp is None or time.monotonic() - self.js_stamp > self.js_timeout:
            raise RuntimeError("no recent /joint_states")
        # a joint that /joint_states lacks (e.g. right joint 2 with right_joint2_fixed) only matters to groups
        # that move it; _on_solve refuses those
        s = {k: float(self.js.get(w, 0.0)) for k, w in WALKIE_JOINTS.items()}
        s.update(x=0.0, y=0.0, yaw=0.0)
        if with_base:
            T = self._lookup(self.map_frame, BASE_FRAME)
            s.update(x=float(T[0, 3]), y=float(T[1, 3]), yaw=float(np.arctan2(T[1, 0], T[0, 0])))
        return s

    def _lookup(self, target, source):
        try:
            t = self.tf.lookup_transform(target, source, Time())
        except TransformException as e:
            raise RuntimeError(f"no transform {target} <- {source}: {e}") from e
        return _matrix(t.transform.rotation, t.transform.translation)

    def _seeds(self, group, state):
        """IK start states: the robot now, then the target arms at their rest pose, then at home."""
        sides = GROUPS[group][0]
        home = self.goal.walkie.home_state
        out = [state]
        for pose in (ARM_REST_POSE, home):
            s = dict(state)
            for side in sides:
                s.update({n: pose[n] for n in ARM_JOINTS[side]})
            out.append(s)
        return out

    def _collisions(self, group, names, values, timeout):
        """Contacts of the goal in move_group's planning scene ([] = valid); None if it cannot be checked."""
        if not self.validity.wait_for_service(timeout_sec=0.2):
            return None
        rs = RobotState(is_diff=True)
        base = [n for n in names if "/" in n]          # planar base: multi-DOF, the rest single joints
        rs.joint_state.name = [n for n in names if n not in base]
        rs.joint_state.position = [v for n, v in zip(names, values) if n not in base]
        if base:
            x, y, th = (values[names.index(b)] for b in base)
            rs.multi_dof_joint_state.joint_names = [base[0].split("/")[0]]
            t = Transform()
            t.translation.x, t.translation.y = x, y
            t.rotation.z, t.rotation.w = float(np.sin(th / 2)), float(np.cos(th / 2))
            rs.multi_dof_joint_state.transforms = [t]
        done = threading.Event()
        future = self.validity.call_async(GetStateValidity.Request(robot_state=rs, group_name=group))
        future.add_done_callback(lambda _: done.set())
        if not done.wait(timeout):
            self.validity.remove_pending_request(future)
            return None
        res = future.result()
        return [] if res.valid else sorted({f"{c.contact_body_1} - {c.contact_body_2}" for c in res.contacts})

    def _goals(self, group, state, targets, margin):
        """Goals to choose from, the preferred one first. Not all are reached; none is collision-checked."""
        for k, seed in enumerate(self._seeds(group, state) if self.check_validity or margin else [state]):
            r = self.goal.solve(group, seed, targets)
            if r.success and k:
                r.message += f" (from seed {('rest pose', 'home')[k - 1]})"
            if r.success and margin:
                if "xy" in GROUPS[group][1]:
                    settled = self.goal.settle(group, r)
                    settled.reach = self.goal.reach_on(group, settled, margin)
                    yield settled
                r.reach = self.goal.reach_on(group, r, margin)
            yield r

    def _solve_valid(self, group, state, targets, margin):
        """The first valid goal from which the hands can go on by margin, or else the one with the most reach;
        without any valid goal, why not. A goal that could not be checked is the answer only when no other was."""
        best, failed, collided = None, None, False
        start = time.monotonic()
        goals = self._goals(group, state, targets, margin)
        while not (best or failed) or time.monotonic() - start < (REACH_SEARCH_TIME if best else SEARCH_TIME):
            r = next(goals, None)
            if r is None:
                break
            if not r.success:
                failed = failed or r
                continue
            if best and r.reach <= best.reach:
                continue
            left = CHECK_TIME - (time.monotonic() - start)
            if left <= 0.0 and (best or failed):
                break
            contacts = self._collisions(group, r.joint_names, r.positions, min(
                self.validity_timeout, max(0.1, left))) if self.check_validity else []
            if contacts:
                r.success = False
                r.message = f"goal in collision ({', '.join(contacts[:3])})"
                failed, collided = failed if collided else r, True
                continue
            if contacts is None:
                if best or collided:     # they were checked: keep that answer
                    break
                r.message += " (not collision-checked: /check_state_validity did not answer)"
            best = r
            if r.reach >= margin or contacts is None:
                break
        if best and best.reach < margin:
            best.message += f"; from there, the hands can go on for {100 * best.reach:.0f} of {100 * margin:.0f} cm"
        return best or failed

    def _on_solve(self, req, res):
        t0 = time.monotonic()
        try:
            if req.group_name not in GROUPS:
                raise RuntimeError(f"group '{req.group_name}' not supported (one of {', '.join(GROUPS)})")
            if len(req.link_names) != len(req.poses):
                raise RuntimeError("link_names and poses differ in length")
            if not 0.0 <= req.reach_margin < math.inf:
                raise RuntimeError(f"reach_margin {req.reach_margin} is not a distance")
            with_base = "xy" in GROUPS[req.group_name][1]
            world = self.map_frame if with_base else BASE_FRAME
            state = self._state(with_base)
            missing = [n for n in self.goal.variables(req.group_name) if "/" not in n and n not in self.js]
            if missing:
                raise RuntimeError(f"/joint_states lacks {missing}")
            targets = []
            for link, ps in zip(req.link_names, req.poses):
                frame = ps.header.frame_id or BASE_FRAME
                T = _matrix(ps.pose.orientation, ps.pose.position)
                if frame != world:
                    T = self._lookup(world, frame) @ T
                targets.append((link, T[:3, :3], T[:3, 3]))
            r = self._solve_valid(req.group_name, state, targets, req.reach_margin)
        except Exception as e:           # answer every request, whatever went wrong
            res.success, res.message = False, f"{type(e).__name__}: {e}" if not isinstance(e, RuntimeError) else str(e)
            self.get_logger().error(f"{req.group_name}: {res.message}")
            return res
        res.success, res.message, res.solver = r.success, r.message, r.solver or ""
        res.reach = r.reach if r.success else 0.0
        res.joint_names, res.positions = r.joint_names, r.positions
        res.position_errors, res.rotation_errors = r.position_errors, r.rotation_errors
        text = f"{req.group_name}: {r.message} ({time.monotonic() - t0:.2f} s)"
        if r.success:                    # rclpy wants one severity per call site
            self.get_logger().info(text)
        else:
            self.get_logger().warn(text)
        return res


def main():
    rclpy.init()
    node = IKServer()
    executor = MultiThreadedExecutor(num_threads=THREADS)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            try:
                rclpy.shutdown()
            except RuntimeError:         # rmw_zenoh: the session may already be closed on Ctrl-C
                pass


if __name__ == "__main__":
    main()
