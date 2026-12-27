#!/usr/bin/env python3
"""
Prepares the head camera cloud for MoveIt's octomap: no floor, no robot, and old voxels on the robot erased.
launch/moveit_hybrid.launch.py starts it when MoveIt plans in a map frame.

    in:  /zed_head/zed_node/point_cloud/cloud_registered   (must be organized; 640 x 360 in MuJoCo)
    out: /move_group/head_cloud_filtered                   (the launch file sets it as head_cloud.point_cloud_topic)

The floor has to go because whole-body plans check the base against the octomap: a floor voxel is 3 cm high, and the
wheels stand in it.

MoveIt's PointCloudOctomapUpdater has a built-in robot filter that does two things with each point:
  - a point inside its robot mask erases the voxel there and frees the cells between it and the camera;
  - a point beyond max_range only frees the cells along its ray.
So points must not simply be deleted (NaN): then nothing erases a voxel that landed on the robot, and it stays.
This node keeps every step-th pixel in both directions and sends MoveIt:
  - floor points (below min_z in the map): moved along their ray beyond max_range, so they only free cells;
  - robot points (within self_margin of the robot model at the image's time stamp): left out, because MoveIt's mask
    misses some of them (below);
  - points sampled inside the robot model where the camera looks at it: they are inside MoveIt's mask, so MoveIt
    erases every voxel on the robot at each image;
  - all other points: unchanged.

Why MoveIt's mask misses points: the collision mesh of openarm_*_wristcam_bracket is only the camera box (4 cm wide),
but the part the camera sees is 17 cm wide. Its ends became voxels next to the gripper and stopped motions
("path to execute became invalid"). The visual mesh is used for that link here.
"""
import json
import os

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2, PointField
from tf2_ros import Buffer, TransformException, TransformListener

BRACKET_MESH = "meshes/openarm/ee/openarm_hand/visual/wristcam_bracket.stl"
BRACKET_RPY, BRACKET_XYZ = (3.125, -1.57, 0.0), (0.0095, 0.0, -0.0055)     # its origin in the URDF
# camera body axes (x forward, y left, z up: the real ZED's cloud) -> optical axes (z forward, x right, y down)
BODY_TO_OPTICAL = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], dtype=np.float32)
FAR = 10.0                # m, beyond head_cloud.max_range (2.5)


def _matrix(t):
    q, p = t.transform.rotation, t.transform.translation
    x, y, z, w = q.x, q.y, q.z, q.w
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]], dtype=np.float32)
    return R, np.array([p.x, p.y, p.z], dtype=np.float32)


def _bracket_spheres(path, cell=0.02):
    """Spheres covering the surface of the bracket's visual mesh (binary STL, mm), in the link frame."""
    raw = open(path, "rb").read()
    n = int(np.frombuffer(raw, "<u4", 1, 80)[0])
    tri = np.frombuffer(raw, np.dtype([("n", "<3f4"), ("v", "<f4", (3, 3)), ("a", "<u2")]), n, 84)["v"] * 0.001
    k = 12                                  # points on each triangle, so large flat faces are covered too
    ij = np.array([(i / k, j / k) for i in range(k + 1) for j in range(k + 1 - i)], dtype=np.float32)
    pts = (tri[:, None, 0] + ij[None, :, :1] * (tri[:, None, 1] - tri[:, None, 0])
           + ij[None, :, 1:] * (tri[:, None, 2] - tri[:, None, 0])).reshape(-1, 3)
    (r, p, y), c, s = BRACKET_RPY, np.cos, np.sin
    R = (np.array([[c(y), -s(y), 0], [s(y), c(y), 0], [0, 0, 1]]) @ np.array([[c(p), 0, s(p)], [0, 1, 0], [-s(p), 0, c(p)]])
         @ np.array([[1, 0, 0], [0, c(r), -s(r)], [0, s(r), c(r)]]))
    pts = pts @ R.T + np.array(BRACKET_XYZ)
    centers = (np.unique(np.floor(pts / cell).astype(int), axis=0) + 0.5) * cell
    return centers.astype(np.float32), np.full(len(centers), cell * 0.87, dtype=np.float32)


def _inside_samples(c, r, cell=0.02):
    """Sphere centers and grid points inside the spheres. Only inside: around the hands MoveIt's mask ends closer
    to the model than its padding says, and a point outside the mask becomes a voxel."""
    lo, hi = (c - r[:, None]).min(0), (c + r[:, None]).max(0)
    g = np.stack(np.meshgrid(*[np.arange(a, b + cell, cell) for a, b in zip(lo, hi)], indexing="ij"), -1).reshape(-1, 3)
    d = np.linalg.norm(g[:, None] - c[None], axis=2) - r
    return np.vstack([c, g[(d < -0.003).any(1)]]).astype(np.float32)


class GroundFilter(Node):
    def __init__(self):
        super().__init__("ground_filter")
        p = lambda n, d: self.declare_parameter(n, d).value  # noqa: E731
        self.min_z = p("min_z", 0.10)
        self.max_range = p("max_range", 5.0)       # farther points (no-hit, ~110 m) are left alone
        self.margin = p("self_margin", 0.04)
        self.step = p("step", 8)                   # every step-th pixel in both directions
        self.frame = p("fixed_frame", "map")
        self.optical = p("optical_axes", True)     # False: the cloud has body axes (x forward), as from the real ZED
        spheres = json.load(open(p("spheres", os.path.join(
            get_package_share_directory("walkie_hybrid_planner"), "config", "walkie_spheres.json"))))["spheres"]
        bracket = _bracket_spheres(os.path.join(get_package_share_directory("walkie_description"), BRACKET_MESH))
        self.links = {}          # link -> (centers, radii) of the robot model, points inside MoveIt's mask
        for link, sph in spheres.items():
            if not sph:
                continue
            c = np.array([x["center"] for x in sph], dtype=np.float32)
            r = np.array([x["radius"] for x in sph], dtype=np.float32)
            inside = _inside_samples(c, r)        # from the collision model: MoveIt knows this part
            if link.endswith("wristcam_bracket"):
                c, r = np.vstack([c, bracket[0]]), np.concatenate([r, bracket[1]])
            self.links[link] = (c, r, inside)
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)      # its callbacks run in a second executor thread
        self.pub = self.create_publisher(PointCloud2, p("output", "/move_group/head_cloud_filtered"), 5)
        self.create_subscription(PointCloud2, p("input", "/zed_head/zed_node/point_cloud/cloud_registered"),
                                 self.on_cloud, qos_profile_sensor_data)
        self.count = 0
        self.get_logger().info(f"ground filter: floor below z {self.min_z} m ({self.frame}) and the robot "
                               f"(+{self.margin} m) removed; {sum(len(x[2]) for x in self.links.values())} "
                               "erase points on the robot")

    def on_cloud(self, msg):
        cam, stamp = msg.header.frame_id, Time.from_msg(msg.header.stamp)
        try:
            R, p = _matrix(self.tf.lookup_transform(self.frame, cam, stamp, Duration(seconds=0.2)))
            pose = {link: _matrix(self.tf.lookup_transform(cam, link, stamp, Duration(seconds=0.1)))
                    for link in self.links}
        except TransformException as e:       # without the robot's pose at the image, its points cannot be removed
            self.get_logger().warn(f"cloud skipped, no transform: {e}", throttle_duration_sec=5.0)
            return
        off = {f.name: f.offset // 4 for f in msg.fields}
        s = self.step
        grid = np.frombuffer(msg.data, dtype=np.float32).reshape(msg.height, msg.width, -1)[::s, ::s]
        grid = grid[..., [off["x"], off["y"], off["z"]]].copy()
        pts = grid.reshape(-1, 3)
        rng = np.linalg.norm(pts, axis=1)
        ok = np.isfinite(rng) & (rng > 0.01)

        robot = np.zeros(len(pts), dtype=bool)
        near = np.flatnonzero(ok & (rng < 2.0))         # the robot is never farther than this from the camera
        for link, (Rl, pl) in pose.items():
            c, r, _ = self.links[link]
            cc = c @ Rl.T + pl
            lo, hi = (cc - r[:, None]).min(0) - self.margin, (cc + r[:, None]).max(0) + self.margin
            q = near[((pts[near] > lo) & (pts[near] < hi)).all(1)]
            if q.size:
                robot[q[((((pts[q, None] - cc[None]) ** 2).sum(2)) < (r + self.margin) ** 2).any(1)]] = True

        with np.errstate(invalid="ignore"):
            floor = ok & ~robot & (rng < self.max_range) & (pts @ R[2] + p[2] < self.min_z)
        keep = pts[ok & ~robot & ~floor]
        free = pts[floor] * (FAR / rng[floor])[:, None]
        erase = self._erase_points(pose, grid, rng.reshape(grid.shape[:2]), robot.reshape(grid.shape[:2]))
        self._publish(msg.header, np.vstack([keep, free, erase]))
        self.count += 1
        if self.count == 1:
            self.get_logger().info(f"first cloud: {len(keep)} points kept, {len(free)} floor, {int(robot.sum())} robot, "
                                   f"{len(erase)} erase points")

    def _erase_points(self, pose, grid, rng, robot):
        """Robot model points the camera looks at. Points hidden behind something else are left out: MoveIt also
        frees the ray up to each point, which would cut a hole into the table above a hand."""
        q = np.vstack([self.links[link][2] @ Rl.T + pl for link, (Rl, pl) in pose.items()])
        if not self.optical:
            q, grid = q @ BODY_TO_OPTICAL.T, grid @ BODY_TO_OPTICAL.T
        q = q[q[:, 2] > 0.05]
        h, w = rng.shape
        good = np.argwhere(np.isfinite(rng) & (grid[..., 2] > 0.05))
        if len(good) < 10 or not len(q):
            return np.zeros((0, 3), dtype=np.float32)
        # pixel = a * x/z + b, fitted from the organized cloud itself
        g = grid[good[:, 0], good[:, 1]]
        au, bu = np.polyfit(g[:, 0] / g[:, 2], good[:, 1], 1)
        av, bv = np.polyfit(g[:, 1] / g[:, 2], good[:, 0], 1)
        u = np.rint(au * q[:, 0] / q[:, 2] + bu).astype(int)
        v = np.rint(av * q[:, 1] / q[:, 2] + bv).astype(int)
        k = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        q, u, v = q[k], u[k], v[k]
        depth, d = rng[v, u], np.linalg.norm(q, axis=1)
        q = q[(d < depth) | (robot[v, u] & (d < depth + 0.2))]
        return q if self.optical else q @ BODY_TO_OPTICAL

    def _publish(self, header, pts):
        pts = np.ascontiguousarray(pts, dtype=np.float32)
        out = PointCloud2(header=header, height=1, width=len(pts), is_bigendian=False, point_step=12,
                          row_step=12 * len(pts), is_dense=True,
                          fields=[PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1)
                                  for i, n in enumerate("xyz")])
        out.data = pts.tobytes()
        self.pub.publish(out)


def main():
    rclpy.init()
    node = GroundFilter()
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
