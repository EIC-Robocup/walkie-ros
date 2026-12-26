"""
hybrid_optimizer_server: the GPU side of the MoveIt pipeline "MonoPi".

Service ~/optimize (walkie_hybrid_planner/srv/OptimizePath), called by the planner plugin inside move_group:
start state, joint goal and the planning scene in; up to four candidate paths out (HybridOptimizer.plan). The
plugin checks them with MoveIt and falls back to OMPL when none is valid, so a slow, missing or wrong answer
here only costs time.

At startup the node reads move_group's robot_description (parameter of move_group_node, or this node's own
robot_description parameter), builds the model and compiles every shape the planner uses (the first start can
take a few minutes; PyTorch caches the compiled kernels on disk for later starts). Requests that arrive before
that answer "warming up", and the plugin uses its fallback.
"""
import hashlib
import math
import os
import threading
import time

import numpy as np
import rclpy
import torch
from ament_index_python.packages import get_package_share_directory
from rcl_interfaces.srv import GetParameters
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node

from walkie_hybrid_planner.srv import OptimizePath

from . import sdf as sdf_mod
from .model import DOF, JOINTS, MAX_GROUPS, Robot
from .optimizer import HybridOptimizer, T_LONG, T_SHORT, straight


def _wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def _quat_to_R(q):
    x, y, z, w = q.x, q.y, q.z, q.w
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class OptimizerServer(Node):
    def __init__(self):
        super().__init__("hybrid_optimizer_server")
        share = get_package_share_directory("walkie_hybrid_planner")
        self.declare_parameter("spheres_file", os.path.join(share, "config", "walkie_spheres.json"))
        self.declare_parameter("robot_description", "")
        self.declare_parameter("move_group_node", "/move_group")
        self.declare_parameter("device", "cuda" if torch.cuda.is_available() else "cpu")
        self.declare_parameter("compile", True)
        self.declare_parameter("margin", 0.01)
        self.declare_parameter("region_margin", 1.3)
        self.declare_parameter("speeds.base_xy", 0.5)
        self.declare_parameter("speeds.base_yaw", 1.0)
        self.declare_parameter("speeds.lift", 0.15)
        self.declare_parameter("speeds.arm", 3.0)
        p = lambda n: self.get_parameter(n).value  # noqa: E731
        self.device = p("device")
        self.use_compile = bool(p("compile")) and self.device == "cuda"
        self.margin = float(p("margin"))
        self.region_margin = float(p("region_margin"))
        self.speeds = {k: float(p(f"speeds.{k}")) for k in ("base_xy", "base_yaw", "lift", "arm")}
        self.spheres_file = p("spheres_file")
        self.robot = None
        self.planner = None
        self.urdf_hash = None
        self.ready = False
        self.lock = threading.Lock()
        self._scene_key = None
        self._floor = None
        self.srv = self.create_service(OptimizePath, "~/optimize", self.on_request,
                                       callback_group=ReentrantCallbackGroup())
        self._param_client = self.create_client(GetParameters, f"{p('move_group_node')}/get_parameters",
                                                callback_group=MutuallyExclusiveCallbackGroup())
        urdf = p("robot_description")
        threading.Thread(target=self._startup, args=(urdf,), daemon=True).start()

    # ------------------------------------------------------------------ model

    def _startup(self, urdf):
        while not urdf and rclpy.ok():
            urdf = self._fetch_description()
            if not urdf:
                self.get_logger().info("waiting for move_group's robot_description ...", throttle_duration_sec=30.0)
                time.sleep(2.0)
        if urdf:
            self._build(urdf)

    def _fetch_description(self):
        if not self._param_client.wait_for_service(timeout_sec=1.0):
            return ""
        future = self._param_client.call_async(GetParameters.Request(names=["robot_description"]))
        t0 = time.monotonic()
        while not future.done() and time.monotonic() - t0 < 5.0:
            time.sleep(0.05)
        if not future.done() or not future.result().values:
            return ""
        return future.result().values[0].string_value

    def _build(self, urdf):
        with self.lock:
            self.ready = False
            t0 = time.monotonic()
            self.get_logger().info(f"building the model on {self.device} and compiling (first start: minutes) ...")
            self.robot = Robot(urdf, self.spheres_file, self.speeds, device=self.device,
                               compile_check=self.use_compile)
            self.planner = HybridOptimizer(self.robot, use_compile=self.use_compile)
            self.urdf_hash = hashlib.sha1(urdf.encode()).hexdigest()
            self._scene_key = None
            self._warmup()
            self.ready = True
            self.get_logger().info(f"ready ({time.monotonic() - t0:.1f} s)")

    def _warmup(self):
        """Compile and capture every shape plan() uses: one and four seeds at both lengths, the IK batches."""
        r = self.robot
        start = np.clip(r.default, r.lower0, r.upper0)
        start[:3] = 0.0
        lo, hi = sdf_mod.region([[0, 0], [2, 0]], self.region_margin)
        grid = sdf_mod.SceneGrid(lo, hi, self.device)
        occ = grid.occupancy([(np.eye(3), np.array([1.0, 0.6, 0.4]), np.array([0.3, 0.3, 0.4]))], ([], []))
        r.set_scene(grid.field(occ)[None], lo, hi - lo, {})
        for drive in (0.0, 2.0):
            goal = start.copy()
            goal[0] = drive
            goal[4:] += 0.3
            active = list(range(DOF))
            r.configure({}, {0: (-1, 3), 1: (-1, 1), 2: (-math.pi, math.pi)})
            r.relax_for([start, goal], self.margin)
            T = T_LONG if drive > 1.0 else T_SHORT
            for K in (1, 4):
                self.planner._optimizer(K, T).optimize(np.stack([straight(start, goal, T)] * K), start, goal)
            for side, arm in (("left", range(4, 11)), ("right", range(11, 18))):
                for act in ([3, *arm], [0, 1, 2, 3, *arm]):
                    self.planner._ik_solver(side, act, 2 * T).run(np.repeat(start[None], 2 * T, 0),
                                                                  np.zeros((2 * T, 3)), np.repeat(np.eye(3)[None], 2 * T, 0))
            for k in range(4, 11):                     # every batch size check() pads to (16 .. CHECK_BATCH)
                r.check(np.repeat(start[None], 2 ** k, 0))
        if self.device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------ request

    def on_request(self, req, res):
        t0 = time.monotonic()
        res.success = False
        if not self.ready:
            if req.robot_description and self.robot is None and self.lock.acquire(blocking=False):
                self.lock.release()
                threading.Thread(target=self._build, args=(req.robot_description,), daemon=True).start()
            res.message = "warming up"
            return res
        if not self.lock.acquire(blocking=False):
            res.message = "busy"
            return res
        held = True
        try:
            if req.robot_description and hashlib.sha1(req.robot_description.encode()).hexdigest() != self.urdf_hash:
                self.get_logger().warn("robot_description changed: rebuilding the model")
                self.lock.release()
                held = False
                threading.Thread(target=self._build, args=(req.robot_description,), daemon=True).start()
                res.message = "warming up (new robot_description)"
                return res
            self._plan(req, res, t0)
        except Exception as e:  # noqa: BLE001 - the plugin falls back on any failure
            self.get_logger().error(f"optimizer failed: {e!r}")
            res.success = False
            res.message = f"error: {e}"
        finally:
            if held:
                self.lock.release()
        res.time_s = time.monotonic() - t0
        return res

    def _plan(self, req, res, t0):
        r = self.robot
        names = list(req.state_names)
        planar = next((n[:-len("/theta")] for n in names if n.endswith("/theta")), None)
        index = {n: k for k, n in enumerate(JOINTS)}
        if planar:
            index.update({f"{planar}/x": 0, f"{planar}/y": 1, f"{planar}/theta": 2})
        start = np.clip(r.default.copy(), r.lower0, r.upper0)
        start[:3] = 0.0
        for n, v in zip(names, req.state_positions):
            if n in index:
                start[index[n]] = v
        active, missing = [], []
        goal = start.copy()
        for n, v in zip(req.joint_names, req.goal_positions):
            if n in index:
                active.append(index[n])
                goal[index[n]] = v
            else:
                missing.append(n)
        if missing:
            res.message = f"group joints not in the optimizer's model: {missing}"
            return
        goal[2] = start[2] + _wrap(goal[2] - start[2])
        fixed = {k: start[k] for k in range(DOF) if k not in active}
        bounds = {2: (min(start[2], goal[2]) - math.pi, max(start[2], goal[2]) + math.pi)}
        if len(req.workspace_min) >= 2 and len(req.workspace_max) >= 2:
            for k in (0, 1):
                bounds[k] = (min(req.workspace_min[k], start[k], goal[k]), max(req.workspace_max[k], start[k], goal[k]))
        r.configure(fixed, bounds)
        floor = self._scene(req, start, goal)
        t_scene = time.monotonic() - t0
        r.relax_for([start, goal], self.margin)
        deadline = t0 + max(0.2, req.timeout - 0.15) if req.timeout > 0 else None
        paths, stage = self.planner.plan(start, goal, active, floor_plan=floor, deadline=deadline)
        res.stage = stage
        self.get_logger().info(
            f"{req.group_name}: {len(paths)} candidates ({stage}) in {time.monotonic() - t0:.3f} s (scene "
            f"{t_scene:.3f} s: {len(req.box_poses)} boxes, {len(req.voxel_sizes)} voxels, {len(req.object_ids)} objects)")
        if not paths:
            res.message = f"no collision-free path ({stage})"
            return
        order = [index[n] for n in req.joint_names]
        flat, lengths = [], []
        for p in paths:
            flat.append(np.asarray(p)[:, order].reshape(-1))
            lengths.append(len(p))
        res.candidate_lengths = lengths
        res.positions = np.concatenate(flat).astype(float).tolist()
        res.success = True
        res.message = f"{len(paths)} candidates"

    def _scene(self, req, start, goal):
        """Distance fields for this request (cached while the scene and region stay the same); returns the base's
        floor plan (blocked [nx, ny], lo [2], cell size) for the route seed."""
        r = self.robot
        lo, hi = sdf_mod.region([start[:2], goal[:2]], self.region_margin)
        h = hashlib.sha1()
        h.update(np.round(np.r_[lo, hi], 3).tobytes())
        for part in (req.object_ids, req.allowed_link):
            h.update("\n".join(part).encode())
        for part in (req.box_object, req.allowed_object, req.voxel_object):
            h.update(np.asarray(part, np.uint32).tobytes())
        h.update(np.asarray(req.voxel_centers, np.float32).tobytes())
        h.update(np.asarray(req.voxel_sizes, np.float32).tobytes())
        for pose, size in zip(req.box_poses, req.box_sizes):
            h.update(np.array([pose.position.x, pose.position.y, pose.position.z, pose.orientation.x,
                               pose.orientation.y, pose.orientation.z, pose.orientation.w,
                               size.x, size.y, size.z]).tobytes())
        key = h.hexdigest()
        if key == self._scene_key:
            return self._floor

        grid = sdf_mod.SceneGrid(lo, hi, self.device)
        n_obj = len(req.object_ids)
        boxes = [[] for _ in range(n_obj)]
        for o, pose, size in zip(req.box_object, req.box_poses, req.box_sizes):
            boxes[o].append((_quat_to_R(pose.orientation), np.array([pose.position.x, pose.position.y,
                                                                     pose.position.z]),
                             np.array([size.x, size.y, size.z]) / 2))
        vc = np.asarray(req.voxel_centers, np.float32).reshape(-1, 3)
        vs = np.asarray(req.voxel_sizes, np.float32)
        vo = np.asarray(req.voxel_object, np.uint32)
        occ = [grid.occupancy(boxes[o], (vc[vo == o], vs[vo == o])) for o in range(n_obj)]
        allowed = {}
        for o, link in zip(req.allowed_object, req.allowed_link):
            allowed.setdefault(link, set()).add(int(o))
        # one field per set of obstacles a link may not touch
        sets, link_group = [], {}
        for link in r.links:
            s = frozenset(range(n_obj)) - frozenset(allowed.get(link, ()))
            if s not in sets:
                if len(sets) == MAX_GROUPS:
                    s = min(sets, key=lambda x: -len(x))     # too many sets: share the largest (conservative)
                else:
                    sets.append(s)
            link_group[link] = sets.index(s)
        fields, blocked = [], None
        for s in sets:
            o = np.zeros(tuple(grid.dims), bool)
            for k in s:
                o |= occ[k]
            fields.append(grid.field(o))
            if blocked is None and sets.index(s) == link_group.get("base_link", 0):
                blocked = grid.footprint_blocked(o)
        if not sets:
            fields = [grid.field(np.zeros(tuple(grid.dims), bool))]
        if blocked is None:
            blocked = np.zeros(tuple(grid.dims[:2]), bool)
        r.set_scene(torch.stack(fields), lo, hi - lo, link_group)
        self._scene_key = key
        self._floor = (blocked, lo[:2], float(grid.res[:2].max()))
        return self._floor


def main():
    rclpy.init()
    node = OptimizerServer()
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
