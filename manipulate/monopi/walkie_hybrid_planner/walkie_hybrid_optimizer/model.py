"""
Walkie's whole-body planning model on the GPU (PyTorch): forward kinematics of the planned joints, collision
spheres, and signed distances to the scene (a signed distance field, sdf.py) and between the robot's own links.

Model joints (JOINTS): the planar base (x, y, yaw of base_footprint in the planning frame), lift_joint and the
seven joints of each OpenArm. Wheels, head and fingers are fixed at the sphere file's locked values. A request
plans a subset of them (the MoveIt group); the others are locked at the start state.

The kinematics comes from the URDF move_group uses; the collision spheres (config/walkie_spheres.json) were
fitted to walkie's collision meshes. Fixed and locked joints are folded into constant offsets at load time, so a
forward pass is 16 batched joint transforms. MoveIt checks every path the optimizer returns against the real
meshes and octomap; this model only steers the optimizer.
"""
import json
import math
import xml.etree.ElementTree as ET

import numpy as np
import torch

JOINTS = (["base_x", "base_y", "base_yaw", "lift_joint"]
          + [f"openarm_left_joint{i}" for i in range(1, 8)] + [f"openarm_right_joint{i}" for i in range(1, 8)])
DOF = len(JOINTS)
BASE = [0, 1, 2]
LIFT = 3
ARMS = {"left": list(range(4, 11)), "right": list(range(11, 18))}
TCP_LINKS = {"left": "openarm_left_hand_tcp", "right": "openarm_right_hand_tcp"}
FLOOR_PREFIX = "openarm_"     # spheres of these links are also kept above the floor (z = 0)
# lever arm [m] per joint: how far a point on the robot moves per unit of the joint (path lengths, step sizes)
LEVER = np.array([1.0, 1.0, 0.9, 1.0] + [0.75, 0.75, 0.55, 0.45, 0.25, 0.2, 0.15] * 2)
SELF_PAIR_RANGE = 0.08        # m: sphere pairs that never came this close in SELF_PAIR_SAMPLES random states are dropped
SELF_PAIR_SAMPLES = 20000
SELF_TOLERANCE = 0.002        # m of self-overlap tolerated: the sphere fit's own error
MAX_GROUPS = 4                # distance fields per request (one per set of obstacles a link may not touch)
CHECK_BATCH = 1024            # states per validity-check graph (larger batches are split)
_POOL = None


def graph_pool():
    """One memory pool for every CUDA graph of the optimizer. Graphs replay one at a time and their outputs are
    copied right after replay, so they can share it: GPU memory is that of the largest graph, not of all."""
    global _POOL
    if _POOL is None:
        _POOL = torch.cuda.graph_pool_handle()
    return _POOL
FAR = 10.0                    # m: distance of an empty field


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _origin(el):
    T = np.eye(4)
    o = el.find("origin")
    if o is not None:
        T[:3, 3] = [float(v) for v in o.get("xyz", "0 0 0").split()]
        rpy = o.get("rpy")
        if rpy and rpy != "None":
            T[:3, :3] = _rpy(*[float(v) for v in rpy.split()])
    return T


def _axis_rot(axis, a):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    T = np.eye(4)
    T[:3, :3] = np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K
    return T


class Robot:
    def __init__(self, urdf_xml: str, spheres_path: str, speeds: dict, device="cuda", dtype=torch.float32,
                 compile_check: bool = True):
        """speeds: planning speeds that set the optimizer's time scaling and the IK's step weights,
        {"base_xy": m/s, "base_yaw": rad/s, "lift": m/s, "arm": rad/s}. Their ratios are what matter."""
        self.device, self.dtype = device, dtype
        cfg = json.loads(open(spheres_path).read())
        root = ET.fromstring(urdf_xml)
        joints = {j.find("child").get("link"): j for j in root.findall("joint")}
        locked = dict(cfg["locked_joints"])
        locked.update({k.replace("joint1", "joint2"): v for k, v in cfg["locked_joints"].items() if "finger_joint1" in k})
        locked.update({n: v for n, v in cfg["default_joint_position"].items() if n not in JOINTS and n not in locked})
        self.locked = locked

        lim = {}
        for j in root.findall("joint"):
            el = j.find("limit")
            if el is not None and el.get("lower") is not None:
                lim[j.get("name")] = (float(el.get("lower")), float(el.get("upper")))
        missing = [n for n in JOINTS[3:] if n not in lim]
        if missing:
            raise ValueError(f"URDF has no limits for {missing}")
        self.lower0 = np.array([-1e3, -1e3, -1e3] + [lim[n][0] for n in JOINTS[3:]])
        self.upper0 = np.array([1e3, 1e3, 1e3] + [lim[n][1] for n in JOINTS[3:]])
        self.lower, self.upper = self.lower0.copy(), self.upper0.copy()
        self.vmax = np.array([speeds["base_xy"], speeds["base_xy"], speeds["base_yaw"], speeds["lift"]]
                             + [speeds["arm"]] * 14, float)
        self.default = np.array([cfg["default_joint_position"].get(n, 0.0) for n in JOINTS])

        # moving frames: 0 = planning frame; base (planar x, y, yaw); lift; arm joints. Each: (name, parent frame,
        # constant offset parent -> joint origin, joint type, axis, index in q)
        self.frames = [("world", None, np.eye(4), None, None, None)]
        frame_of = {}
        for link in {j.find("parent").get("link") for j in joints.values()} - set(joints):
            frame_of[link] = (0, np.eye(4))           # URDF root(s): the planning frame

        def resolve(link):
            if link in frame_of:
                return frame_of[link]
            if link == "base_footprint":            # planar base (the URDF may root it at base_footprint or world)
                pf, pT = resolve(joints[link].find("parent").get("link")) if link in joints else (0, np.eye(4))
                self.frames.append(("base", pf, pT @ (_origin(joints[link]) if link in joints else np.eye(4)),
                                    "planar", None, 0))
                frame_of[link] = (len(self.frames) - 1, np.eye(4))
                return frame_of[link]
            j = joints[link]
            pf, pT = resolve(j.find("parent").get("link"))
            T = pT @ _origin(j)
            name, jtype = j.get("name"), j.get("type")
            if name in JOINTS:
                axis = [float(v) for v in j.find("axis").get("xyz").split()]
                self.frames.append((name, pf, T, jtype, axis, JOINTS.index(name)))
                frame_of[link] = (len(self.frames) - 1, np.eye(4))
            else:                                    # fixed or locked: a constant transform
                if jtype in ("revolute", "continuous"):
                    T = T @ _axis_rot([float(v) for v in j.find("axis").get("xyz").split()], locked.get(name, 0.0))
                elif jtype == "prismatic":
                    D = np.eye(4)
                    D[:3, 3] = np.array([float(v) for v in j.find("axis").get("xyz").split()]) * locked.get(name, 0.0)
                    T = T @ D
                frame_of[link] = (pf, T)
            return frame_of[link]

        if "base_footprint" not in joints and "base_footprint" not in frame_of:
            raise ValueError("URDF has no base_footprint link")
        frame_of.pop("base_footprint", None)
        centers, radii, sframe, slink, links = [], [], [], [], list(cfg["spheres"])
        for li, link in enumerate(links):
            f, T = resolve(link)
            for s in cfg["spheres"][link]:
                centers.append((T @ np.r_[s["center"], 1.0])[:3])
                radii.append(s["radius"])
                sframe.append(f)
                slink.append(li)
        self.tcp = {side: resolve(link) for side, link in TCP_LINKS.items()}
        self.base_frame = resolve("base_footprint")[0]
        self.links = links
        order = np.argsort(np.array(sframe), kind="stable")      # spheres sorted by frame: one matmul per frame
        centers, radii = [centers[i] for i in order], [radii[i] for i in order]
        sframe, slink = [sframe[i] for i in order], [slink[i] for i in order]
        t = lambda a, dt=dtype: torch.as_tensor(np.asarray(a), dtype=dt, device=device)  # noqa: E731
        self.s_center, self.s_radius = t(centers), t(radii)
        self.s_frame, self.s_link = t(sframe, torch.long), np.array(slink)
        self.floor_mask = t([links[i].startswith(FLOOR_PREFIX) for i in slink], torch.bool)
        self.f_parent = [f[1] for f in self.frames]
        self.f_offset = t(np.stack([f[2] for f in self.frames]))
        self.f_type = [f[3] for f in self.frames]
        self.f_axis = [None if f[4] is None else t(np.asarray(f[4]) / np.linalg.norm(f[4])) for f in self.frames]
        self.f_q = [f[5] for f in self.frames]
        self.lever_t = t(LEVER)
        self.lower_t, self.upper_t = t(self.lower), t(self.upper)
        self.vmax_t = t(self.vmax)
        self._prepare_fk()
        self.s_blocks = self._blocks(self.s_frame)
        self._tcp_t = {side: t(T) for side, (_, T) in self.tcp.items()}

        # scene: MAX_GROUPS distance fields [G, 1, nz, ny, nx] over one box; sphere -> field
        self.sdf = None
        self.sdf_lo = torch.zeros(3, dtype=dtype, device=device)
        self.sdf_span = torch.ones(3, dtype=dtype, device=device)
        self.s_group = torch.zeros(len(radii), dtype=torch.long, device=device)
        # validity thresholds per sphere (world) and per self pair, set per request (relaxed where the start or
        # goal is already closer)
        self.w_thresh = torch.zeros(len(radii), dtype=dtype, device=device)
        self._self_pairs(cfg)
        self.p_thresh = torch.full_like(self.pair_r, -SELF_TOLERANCE)
        self._graphs = {}
        self._compiled = None
        self.compile_check = compile_check and device == "cuda"

    # ------------------------------------------------------------------ kinematics

    def _prepare_fk(self):
        self.f_R, self.f_p = self.f_offset[:, :3, :3].contiguous(), self.f_offset[:, :3, 3].contiguous()
        self.f_K, self.f_K2 = [], []
        for ax in self.f_axis:
            if ax is None:
                self.f_K.append(None)
                self.f_K2.append(None)
                continue
            k = ax.cpu().numpy()
            K = torch.as_tensor(np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]]), dtype=self.dtype,
                                device=self.device)
            self.f_K.append(K)
            self.f_K2.append(K @ K)

    def _frames(self, q):
        """World rotations [B, nF, 3, 3] and positions [B, nF, 3] of the moving frames."""
        B = q.shape[0]
        eye = torch.eye(3, dtype=self.dtype, device=self.device)
        Rs = [eye.expand(B, 3, 3)]
        ps = [torch.zeros(B, 3, dtype=self.dtype, device=self.device)]
        for i in range(1, len(self.frames)):
            pa = self.f_parent[i]
            R = Rs[pa] @ self.f_R[i]
            p = ps[pa] + (Rs[pa] @ self.f_p[i])
            typ = self.f_type[i]
            if typ == "planar":
                c, s = torch.cos(q[:, 2]), torch.sin(q[:, 2])
                z, o = torch.zeros_like(c), torch.ones_like(c)
                Rj = torch.stack([c, -s, z, s, c, z, z, z, o], -1).reshape(B, 3, 3)
                p = p + (R @ torch.stack([q[:, 0], q[:, 1], z], -1)[..., None])[..., 0]
                R = R @ Rj
            elif typ == "prismatic":
                p = p + (R @ self.f_axis[i]) * q[:, self.f_q[i], None]
            else:
                a = q[:, self.f_q[i], None, None]
                R = R @ (eye + torch.sin(a) * self.f_K[i] + (1 - torch.cos(a)) * self.f_K2[i])
            Rs.append(R)
            ps.append(p)
        return torch.stack(Rs, 1), torch.stack(ps, 1)

    @staticmethod
    def _blocks(frame):
        f = frame.cpu().numpy()
        cut = np.r_[0, np.flatnonzero(np.diff(f)) + 1, len(f)]
        return [(int(f[a]), int(a), int(b)) for a, b in zip(cut[:-1], cut[1:])]

    def _place(self, R, p, centers, blocks):
        return torch.cat([R[:, f] @ centers[a:b].T + p[:, f, :, None] for f, a, b in blocks], -1).transpose(1, 2)

    def spheres(self, q):
        """Sphere centres [B, S, 3] in the planning frame."""
        R, p = self._frames(q)
        return self._place(R, p, self.s_center, self.s_blocks)

    def tcp_poses(self, q, side):
        """[B, 4, 4] hand TCP poses in the planning frame."""
        R, p = self._frames(q)
        f = self.tcp[side][0]
        T = self._tcp_t[side]
        M = torch.zeros(q.shape[0], 4, 4, dtype=self.dtype, device=self.device)
        M[:, :3, :3] = R[:, f] @ T[:3, :3]
        M[:, :3, 3] = (R[:, f] @ T[:3, 3]) + p[:, f]
        M[:, 3, 3] = 1
        return M

    # ------------------------------------------------------------------ scene and collision

    def set_scene(self, sdf, lo, span, sphere_group):
        """Distance fields [G, nz, ny, nx] over the box lo .. lo + span (voxel centres at the ends), and the field
        index of every link (dict link -> group). Copied into fixed buffers, so captured CUDA graphs stay valid
        while the grid shape stays the same."""
        sdf = sdf.to(self.device, self.dtype)
        G = sdf.shape[0]
        full = torch.full((MAX_GROUPS, 1, *sdf.shape[1:]), FAR, dtype=self.dtype, device=self.device)
        full[:G, 0] = sdf
        if self.sdf is None or self.sdf.shape != full.shape:
            self.sdf = full
            self._graphs.clear()
            self._compiled = None
        else:
            self.sdf.copy_(full)
        self.sdf_lo.copy_(torch.as_tensor(lo, dtype=self.dtype))
        self.sdf_span.copy_(torch.as_tensor(span, dtype=self.dtype))
        self.s_group.copy_(torch.as_tensor([sphere_group.get(self.links[i], 0) for i in self.s_link],
                                           device=self.device))

    def world_distance(self, ps):
        """Signed distance [B, S] of spheres at ps [B, S, 3] to the obstacles their link may not touch (and to the
        floor for the arms). Differentiable in ps (trilinear interpolation of the field)."""
        B, S, _ = ps.shape
        u = (ps - self.sdf_lo) / self.sdf_span * 2 - 1
        grid = u.reshape(1, 1, 1, B * S, 3).expand(MAX_GROUPS, 1, 1, B * S, 3)
        d = torch.nn.functional.grid_sample(self.sdf, grid, mode="bilinear", padding_mode="border",
                                            align_corners=True).reshape(MAX_GROUPS, B, S)
        d = torch.gather(d, 0, self.s_group.expand(1, B, S))[0] - self.s_radius
        return torch.where(self.floor_mask, torch.minimum(d, ps[..., 2] - self.s_radius), d)

    def _self_pairs(self, cfg):
        """Sphere pairs between links that are not ignored and that came within SELF_PAIR_RANGE in random states."""
        ignore = set()
        for a, bs in cfg["self_collision_ignore"].items():
            for b in bs:
                ignore |= {(a, b), (b, a)}
        buf = np.array([cfg["self_collision_buffer"].get(self.links[i], 0.0) for i in self.s_link])
        S = len(self.s_link)
        I, J = np.triu_indices(S, 1)
        keep = (self.s_link[I] != self.s_link[J]) & np.array(
            [(self.links[self.s_link[a]], self.links[self.s_link[b]]) not in ignore for a, b in zip(I, J)])
        I, J = I[keep], J[keep]
        rr = self.s_radius + torch.as_tensor(buf, dtype=self.dtype, device=self.device)
        it, jt = torch.as_tensor(I, device=self.device), torch.as_tensor(J, device=self.device)
        g = torch.Generator(device="cpu").manual_seed(0)
        best = torch.full((len(I),), 1e9, device=self.device, dtype=self.dtype)
        lo, hi = torch.as_tensor(self.lower0, dtype=self.dtype), torch.as_tensor(self.upper0, dtype=self.dtype)
        lo[:3], hi[:3] = 0, 0                       # self-collision does not depend on the base pose
        with torch.no_grad():
            for _ in range(SELF_PAIR_SAMPLES // 200):
                q = (lo + (hi - lo) * torch.rand(200, DOF, generator=g)).to(self.device, self.dtype)
                p = self.spheres(q)
                d = (p[:, it] - p[:, jt]).norm(dim=-1) - rr[it] - rr[jt]
                best = torch.minimum(best, d.min(0).values)
        k = best < SELF_PAIR_RANGE
        self.pair_i, self.pair_j = it[k], jt[k]
        self.pair_r = (rr[it] + rr[jt])[k]
        if self.device == "cuda":
            torch.cuda.empty_cache()

    def distances(self, q):
        """(world [B, S], self [B, P]) signed distances [m]; negative = penetration."""
        p = self.spheres(q)
        ds = (p[:, self.pair_i] - p[:, self.pair_j]).norm(dim=-1) - self.pair_r
        return self.world_distance(p), ds

    def relax_for(self, states, margin):
        """Validity thresholds for this request: margin [m] from the scene, relaxed for every sphere (and self
        pair) that is already closer in one of `states` (the start and goal), as MoveIt users allow a start that
        touches. Returns the number of relaxed spheres and pairs."""
        qt = torch.as_tensor(np.asarray(states), dtype=self.dtype, device=self.device).reshape(-1, DOF)
        with torch.no_grad():
            dw, ds = self.distances(qt)
            self.w_thresh.copy_(torch.clamp(dw.min(0).values - 1e-3, max=margin))
            self.p_thresh.copy_(torch.clamp(ds.min(0).values - 1e-3, max=-SELF_TOLERANCE))
        return int((self.w_thresh < margin).sum()) + int((self.p_thresh < -SELF_TOLERANCE).sum())

    def _valid(self, q):
        dw, ds = self.distances(q)
        inside = ((q >= self.lower_t - 1e-5) & (q <= self.upper_t + 1e-5)).all(-1)
        return (dw >= self.w_thresh).all(-1) & (ds >= self.p_thresh).all(-1) & inside

    def _check_fn(self):
        if self._compiled is None:
            self._compiled = torch.compile(self._valid, dynamic=False) if self.compile_check else self._valid
        return self._compiled

    def check(self, q):
        """Valid [B] bool (this model's view; MoveIt has the final say). Batches are padded to a power of two and
        run as CUDA graphs on the GPU."""
        q = torch.as_tensor(np.asarray(q) if not torch.is_tensor(q) else q, dtype=self.dtype,
                            device=self.device).reshape(-1, DOF)
        B = q.shape[0]
        if self.device != "cuda":
            with torch.no_grad():
                return self._valid(q)
        n = max(16, 1 << (B - 1).bit_length())
        if n > CHECK_BATCH:
            return torch.cat([self.check(q[i:i + CHECK_BATCH]) for i in range(0, B, CHECK_BATCH)])
        if n not in self._graphs:
            qs = q[:1].repeat(n, 1).clone()
            fn = self._check_fn()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s), torch.no_grad():
                for _ in range(2):
                    fn(qs)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=graph_pool()), torch.no_grad():
                out = fn(qs)
            self._graphs[n] = (g, qs, out)
        g, qs, out = self._graphs[n]
        qs[:B] = q
        if B < n:
            qs[B:] = q[-1]
        g.replay()
        return out[:B].clone()

    def configure(self, fixed: dict, bounds: dict):
        """Lock joints at values ({index: value}) and bound others ({index: (lower, upper)}) for one request."""
        self.lower, self.upper = self.lower0.copy(), self.upper0.copy()
        for k, (lo, hi) in bounds.items():
            self.lower[k], self.upper[k] = float(lo), float(hi)
        for k, v in fixed.items():
            self.lower[k] = self.upper[k] = float(v)
        self.lower_t.copy_(torch.as_tensor(self.lower, dtype=self.dtype))
        self.upper_t.copy_(torch.as_tensor(self.upper, dtype=self.dtype))

    # ------------------------------------------------------------------ helpers

    def interpolate(self, path, resolution: float = 0.015):
        """Dense states [N, DOF] along a polyline [K, DOF]: no point of the robot moves more than `resolution`."""
        path = torch.as_tensor(np.asarray(path), dtype=self.dtype, device=self.device)
        out = [path[:1]]
        for a, b in zip(path[:-1], path[1:]):
            n = max(1, int(math.ceil(float(((b - a).abs() * self.lever_t).max()) / resolution)))
            t = torch.linspace(0, 1, n + 1, dtype=self.dtype, device=self.device)[1:, None]
            out.append(a + t * (b - a))
        return torch.cat(out)

    def path_valid(self, path, resolution: float = 0.015) -> bool:
        return bool(self.check(self.interpolate(path, resolution)).all())
