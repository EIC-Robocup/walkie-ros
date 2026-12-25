"""
Batched trajectory optimization on the GPU (CHOMP family) and the two-stage cascade the MoveIt plugin calls.

A trajectory is T waypoints from start to goal (both fixed). The variables are the interior waypoints in
time-scaled coordinates z = q / vmax (seconds of motion at each joint's planning speed), for K seeds at once.
Cost per seed:

  smoothness   W_SMOOTH sum |z[t+1] - 2 z[t] + z[t-1]|^2       no jerky corners
  length       W_LEN sum |z[t+1] - z[t]|^2 + W_WS sum |(q[t+1] - q[t]) lever|^2
                                                              short in time and in how far the robot sweeps
  collision    W_COLL sum relu(act - d)^2 over spheres x states (scene and self; states = waypoints and segment
               midpoints). act = 2.5 cm (1 cm between the robot's own links), capped per sphere by its clearance
               at the start and goal, so a hand that must end close to a table does not push the path away.
  limits       W_LIM squared violation of the joint limits

The gradient is preconditioned with the inverse of the finite-difference matrix (CHOMP's covariant update: a
collision moves a smooth bump of waypoints, never the start or goal) and applied with Adam (one second-moment
scale per seed, cosine-decayed step size). The cost is compiled with torch.compile, and a whole step runs as one
CUDA graph.

Cascade (HybridOptimizer.plan):
  1. one seed: the straight joint line, or, when the base drives, a base route around the obstacles (A* on the
     floor plan of the distance field) with the arms carried
  2. four seeds in parallel: straight line, two hand paths that come in from behind and above the goal (IK of
     the moving hand), and "tuck the arms, drive, reach"
Each stage returns the seeds that pass this model's dense check, best first. MoveIt checks them again; a goal
neither stage solves goes to the plugin's fallback (OMPL RRT-Connect).
"""
import heapq
import math
import time

import numpy as np
import torch

from .model import ARMS, BASE, DOF, LEVER, LIFT, graph_pool

ACTIVATION = 0.025
SELF_ACTIVATION = 0.01
W_COLL, W_SMOOTH, W_LEN, W_WS, W_LIM = 2000.0, 0.4, 0.1, 1.0, 1000.0
LR, BETA2 = 0.01, 0.8
SUB = 1                       # collision samples per segment besides its start
T_SHORT, T_LONG, LONG_DRIVE = 28, 48, 1.0   # waypoints; base drives over LONG_DRIVE m get T_LONG
ITERS = 100


class BatchTrajOpt:
    """K seeds x T waypoints, optimized together; one compiled cost and one CUDA graph per (K, T)."""

    def __init__(self, robot, K, T, iters=ITERS, use_graph=True, use_compile=True):
        self.robot, self.K, self.T, self.iters = robot, K, T, iters
        dev, dt = robot.device, robot.dtype
        self.lever = 1.0 / robot.vmax_t
        self.ws = torch.as_tensor(LEVER, dtype=dt, device=dev) / self.lever
        self.z = torch.zeros(K, T - 2, DOF, dtype=dt, device=dev, requires_grad=True)
        self.z0 = torch.zeros(1, 1, DOF, dtype=dt, device=dev)
        self.z1 = torch.zeros(1, 1, DOF, dtype=dt, device=dev)
        self.m = torch.zeros_like(self.z)
        self.v = torch.zeros(K, 1, 1, dtype=dt, device=dev)
        self.total = torch.full((), float(iters), dtype=dt, device=dev)
        self.step_t = torch.zeros((), dtype=dt, device=dev)
        S, P = robot.s_radius.shape[0], robot.pair_r.shape[0]
        self.act_w = torch.full((S,), ACTIVATION, dtype=dt, device=dev)
        self.act_s = torch.full((P,), SELF_ACTIVATION, dtype=dt, device=dev)
        n = T - 2
        A = 2 * torch.eye(n, dtype=torch.float64) - torch.diag(torch.ones(n - 1, dtype=torch.float64), 1) \
            - torch.diag(torch.ones(n - 1, dtype=torch.float64), -1)
        Minv = torch.linalg.inv(A)
        self.precond = (Minv / Minv.max()).to(dtype=dt, device=dev)
        self.sub = torch.linspace(0, 1, SUB + 2, dtype=dt, device=dev)[:-1]
        self.cost_fn = torch.compile(self._cost, dynamic=False) if use_compile else self._cost
        self.graph = None
        self.use_graph = use_graph and dev == "cuda"

    def _full(self, z):
        return torch.cat([self.z0.expand(z.shape[0], 1, DOF), z, self.z1.expand(z.shape[0], 1, DOF)], 1)

    def _cost(self, z):
        Z = self._full(z)
        acc = Z[:, 2:] - 2 * Z[:, 1:-1] + Z[:, :-2]
        vel = Z[:, 1:] - Z[:, :-1]
        smooth = W_SMOOTH * (acc ** 2).sum((1, 2)) * (self.T ** 2) / 100
        length = W_LEN * (vel ** 2).sum((1, 2)) * self.T
        length = length + W_WS * (vel * self.ws).pow(2).sum((1, 2)) * self.T
        q = Z / self.lever
        r = self.robot
        lim = W_LIM * ((q - r.upper_t).clamp(min=0) ** 2 + (r.lower_t - q).clamp(min=0) ** 2).sum((1, 2))
        a, b = q[:, :-1], q[:, 1:]
        states = (a[:, :, None] + self.sub[None, None, :, None] * (b - a)[:, :, None]).reshape(self.K, -1, DOF)
        states = torch.cat([states, q[:, -1:]], 1)
        n = states.shape[1]
        dw, ds = r.distances(states.reshape(-1, DOF))
        coll = ((self.act_w - dw).clamp(min=0) ** 2).sum(-1) + ((self.act_s - ds).clamp(min=0) ** 2).sum(-1)
        coll = W_COLL * coll.reshape(self.K, n).sum(1) * (30.0 / n)
        return smooth + length + lim + coll, smooth + length

    def _adam_step(self):
        cost, _ = self.cost_fn(self.z)
        g, = torch.autograd.grad(cost.sum(), self.z)
        g = torch.einsum("st,ktd->ksd", self.precond, g)
        with torch.no_grad():
            self.step_t += 1
            self.m.mul_(0.9).add_(0.1 * g)
            self.v.mul_(BETA2).add_((1 - BETA2) * (g * g).mean((1, 2), keepdim=True))
            mh = self.m / (1 - 0.9 ** self.step_t)
            vh = self.v / (1 - BETA2 ** self.step_t)
            frac = (self.step_t / self.total).clamp(max=1.0)
            lr = LR * (0.05 + 0.95 * 0.5 * (1 + torch.cos(math.pi * frac)))
            self.z.sub_(lr * mh / (vh.sqrt() + 1e-8))
            r = self.robot
            self.z.copy_(torch.maximum(torch.minimum(self.z, r.upper_t * self.lever), r.lower_t * self.lever))

    def _capture(self):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                self._adam_step()
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, pool=graph_pool()):
            self._adam_step()

    def _load(self, seeds):
        with torch.no_grad():
            self.z.copy_(torch.as_tensor(np.asarray(seeds)[:, 1:-1], dtype=self.z.dtype, device=self.z.device)
                         * self.lever)
            self.m.zero_()
            self.v.zero_()
            self.step_t.zero_()

    def optimize(self, seeds, start, goal):
        """seeds [K, T, DOF] (joint space; endpoints replaced) -> (trajectories [K, T, DOF], quality [K])."""
        r, dt, dev = self.robot, self.z.dtype, self.z.device
        with torch.no_grad():
            self.z0.copy_(torch.as_tensor(start, dtype=dt, device=dev) * self.lever)
            self.z1.copy_(torch.as_tensor(goal, dtype=dt, device=dev) * self.lever)
            ends = torch.stack([self.z0[0, 0], self.z1[0, 0]]) / self.lever
            dw, ds = r.distances(ends)
            self.act_w.copy_(dw.min(0).values.clamp(0.0, ACTIVATION))
            self.act_s.copy_(ds.min(0).values.clamp(max=SELF_ACTIVATION))
        self._load(seeds)
        if self.use_graph and self.graph is None:
            self._capture()
            self._load(seeds)
        for _ in range(self.iters):
            if self.graph is not None:
                self.graph.replay()
            else:
                self._adam_step()
        with torch.no_grad():
            _, quality = self.cost_fn(self.z)
            q = (self._full(self.z) / self.lever).detach()
        return q.cpu().numpy(), quality.detach().cpu().numpy()


# ---------------------------------------------------------------------------------------------- seeds

def resample(path, T):
    """A polyline [N, DOF] resampled to T points evenly spaced in swept length."""
    path = np.asarray(path, float)
    seg = np.linalg.norm(np.diff(path, axis=0) * LEVER, axis=1)
    s = np.r_[0, np.cumsum(seg)]
    if s[-1] < 1e-9:
        return np.repeat(path[:1], T, 0)
    u = np.linspace(0, s[-1], T)
    return np.stack([np.interp(u, s, path[:, j]) for j in range(path.shape[1])], 1)


def straight(start, goal, T):
    return start + np.linspace(0, 1, T)[:, None] * (goal - start)


def _smoothstep(x):
    return x * x * (3 - 2 * x)


def tuck_seed(start, goal, rest, T):
    """Arms to the rest pose, the base drives (and the lift moves), then the arms go to the goal."""
    t = np.linspace(0, 1, T)
    base = _smoothstep(np.clip((t - 0.15) / 0.65, 0, 1))[:, None]
    to_rest = _smoothstep(np.clip(t / 0.25, 0, 1))[:, None]
    to_goal = _smoothstep(np.clip((t - 0.65) / 0.35, 0, 1))[:, None]
    q = np.zeros((T, len(start)))
    q[:, :4] = start[:4] + base * (goal[:4] - start[:4])
    arms_mid = start[4:] + to_rest * (rest[4:] - start[4:])
    q[:, 4:] = arms_mid + to_goal * (goal[4:] - arms_mid)
    return q


def via_seed(start, goal, rng, robot, T):
    """Through one random via point: base offset sideways, yaw/lift/arms perturbed (within the limits)."""
    mid = 0.5 * (start + goal)
    d = goal[:2] - start[:2]
    n = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9)
    mid[:2] += n * rng.uniform(-0.8, 0.8) + rng.normal(0, 0.15, 2)
    mid[2] += rng.uniform(-0.8, 0.8)
    mid[3] = rng.uniform(robot.lower[3], robot.upper[3])
    mid[4:] = mid[4:] + rng.uniform(-0.9, 0.9, DOF - 4)
    mid = np.clip(mid, robot.lower, robot.upper)
    return resample(np.stack([start, mid, goal]), T)


def route_seed(blocked, lo, res, start, goal, T, inflation=0.36, min_drive=0.3, overlap=0.6):
    """Seed along a base route: A* (8-connected) on the floor plan `blocked` [nx, ny] (cells of size res, the
    first at lo), around obstacles inflated by `inflation` (the base's spheres reach 0.30 m from its origin), then
    line-of-sight shortcuts. The arms keep their posture and move to the goal's over the last `overlap`. None
    when the base barely moves or no route exists."""
    start, goal = np.asarray(start, float), np.asarray(goal, float)
    if np.linalg.norm(goal[:2] - start[:2]) < min_drive:
        return None
    nx, ny = blocked.shape
    # inflate: a cell is blocked when an obstacle cell is within `inflation`
    r = int(math.ceil(inflation / res))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    disk = np.argwhere(np.hypot(xx, yy) * res <= inflation) - r
    occ = np.argwhere(blocked)
    inflated = np.zeros_like(blocked)
    if len(occ):
        cells = (occ[:, None, :] + disk[None]).reshape(-1, 2)
        ok = (cells[:, 0] >= 0) & (cells[:, 0] < nx) & (cells[:, 1] >= 0) & (cells[:, 1] < ny)
        inflated[cells[ok, 0], cells[ok, 1]] = True
    X, Y = np.meshgrid(lo[0] + res * np.arange(nx), lo[1] + res * np.arange(ny), indexing="ij")
    for p in (start, goal):                     # the robot stands there: its own surroundings are free
        inflated &= (X - p[0]) ** 2 + (Y - p[1]) ** 2 > inflation ** 2

    def cell(p):
        return (int(np.clip(round((p[0] - lo[0]) / res), 0, nx - 1)), int(np.clip(round((p[1] - lo[1]) / res), 0, ny - 1)))

    a, b = cell(start), cell(goal)
    steps = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
             (1, 1, 1.4142), (1, -1, 1.4142), (-1, 1, 1.4142), (-1, -1, 1.4142)]
    dist, prev = {a: 0.0}, {}
    heap = [(math.hypot(b[0] - a[0], b[1] - a[1]), a)]
    while heap:
        _, u = heapq.heappop(heap)
        if u == b:
            break
        du = dist[u]
        for di, dj, w in steps:
            v = (u[0] + di, u[1] + dj)
            if not (0 <= v[0] < nx and 0 <= v[1] < ny) or inflated[v]:
                continue
            nd = du + w
            if nd < dist.get(v, 1e18):
                dist[v], prev[v] = nd, u
                heapq.heappush(heap, (nd + math.hypot(b[0] - v[0], b[1] - v[1]), v))
    if b not in dist:
        return None
    cells = [b]
    while cells[-1] != a:
        cells.append(prev[cells[-1]])
    cells.reverse()

    def line_free(p, q):
        n = int(max(abs(q[0] - p[0]), abs(q[1] - p[1]))) + 1
        return all(not inflated[int(round(p[0] + (q[0] - p[0]) * k / n)), int(round(p[1] + (q[1] - p[1]) * k / n))]
                   for k in range(n + 1))

    keep, i = [cells[0]], 0
    while i < len(cells) - 1:
        j = len(cells) - 1
        while j > i + 1 and not line_free(cells[i], cells[j]):
            j -= 1
        keep.append(cells[j])
        i = j
    pts = np.array([[lo[0] + res * c[0], lo[1] + res * c[1]] for c in keep])
    pts[0], pts[-1] = start[:2], goal[:2]
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    arc = np.r_[0, np.cumsum(seg)] / max(seg.sum(), 1e-9)
    t = np.linspace(0, 1, T)
    u = _smoothstep(t)
    q = start + _smoothstep(np.clip((t - (1 - overlap)) / overlap, 0, 1))[:, None] * (goal - start)
    q[:, 0] = np.interp(u, arc, pts[:, 0])
    q[:, 1] = np.interp(u, arc, pts[:, 1])
    q[:, 2] = start[2] + u * (goal[2] - start[2])
    return q


# ---------------------------------------------------------------------------------------------- IK (hand paths)

ROT_SCALE = 0.1               # m per rad: orientation error against position error


def _rotvec(R):
    c = ((R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2] - 1) / 2).clamp(-1 + 1e-7, 1 - 1e-7)
    a = torch.acos(c)
    v = torch.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], -1)
    s = torch.sin(a)
    k = torch.where(s > 1e-4, a / (2 * s), torch.full_like(a, 0.5))
    return v * k[:, None]


class IKSolver:
    """Damped least squares for a batch of B hand targets, ITERS_PER_GRAPH iterations per CUDA graph. The step
    is weighted by the squared planning speeds: the minimum-time correction, so the slow lift and base move only
    when the fast arm joints cannot reach."""
    ITERS_PER_GRAPH = 10

    def __init__(self, robot, side, active, B, lam=1e-4, eps=1e-4):
        self.robot, self.side, self.B = robot, side, B
        dev, dt = robot.device, robot.dtype
        self.act = torch.as_tensor(active, device=dev)
        self.n = len(active)
        self.q = torch.zeros(B, DOF, dtype=dt, device=dev)
        self.p = torch.zeros(B, 3, dtype=dt, device=dev)
        self.R = torch.eye(3, dtype=dt, device=dev).repeat(B, 1, 1)
        self.w = (robot.vmax_t[self.act] ** 2).clone()
        self.lam, self.eps = lam, eps
        self.eye = torch.eye(6, dtype=dt, device=dev)
        self.rows = torch.arange(self.n, device=dev)
        self.graph = None

    def _error(self, q, p, R):
        T = self.robot.tcp_poses(q, self.side)
        return torch.cat([p - T[:, :3, 3], ROT_SCALE * _rotvec(R @ T[:, :3, :3].transpose(1, 2))], -1)

    def _iterate(self):
        r, q, n, B = self.robot, self.q, self.n, self.B
        e = self._error(q, self.p, self.R)
        Q = q.unsqueeze(0).repeat(n, 1, 1)
        Q[self.rows, :, self.act] += self.eps
        E = self._error(Q.reshape(-1, DOF), self.p.repeat(n, 1), self.R.repeat(n, 1, 1)).reshape(n, B, 6)
        J = ((e.unsqueeze(0) - E) / self.eps).permute(1, 2, 0)
        A = (J * self.w) @ J.transpose(1, 2) + self.lam * self.eye
        x, _ = torch.linalg.solve_ex(A, e.unsqueeze(-1))
        dq = self.w * (J.transpose(1, 2) @ x).squeeze(-1)
        s = (dq.abs() / (0.2 * self.w.sqrt())).amax(-1, keepdim=True).clamp(min=1.0)
        q[:, self.act] = torch.minimum(torch.maximum(q[:, self.act] + dq / s, r.lower_t[self.act]), r.upper_t[self.act])

    def run(self, seeds, p_t, R_t, iters=40):
        r = self.robot
        t = lambda x: torch.as_tensor(np.asarray(x), dtype=r.dtype, device=r.device)  # noqa: E731
        seeds = t(seeds).reshape(-1, DOF)
        b = seeds.shape[0]

        def load():
            with torch.no_grad():
                self.q[:b] = seeds
                self.q[b:] = seeds[-1]
                self.p[:b] = t(p_t).reshape(-1, 3)
                self.R[:b] = t(R_t).reshape(-1, 3, 3)
                self.p[b:] = self.p[b - 1]
                self.R[b:] = self.R[b - 1]

        load()
        if r.device == "cuda" and self.graph is None:
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s), torch.no_grad():
                for _ in range(2):
                    self._iterate()
            torch.cuda.current_stream().wait_stream(s)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, pool=graph_pool()), torch.no_grad():
                for _ in range(self.ITERS_PER_GRAPH):
                    self._iterate()
            load()
        for _ in range(max(1, iters // self.ITERS_PER_GRAPH)):
            if self.graph is not None:
                self.graph.replay()
            else:
                with torch.no_grad():
                    for _ in range(self.ITERS_PER_GRAPH):
                        self._iterate()
        return self.q[:b].detach().cpu().numpy()


def _rodrigues(v):
    a = np.linalg.norm(v)
    if a < 1e-9:
        return np.eye(3)
    k = v / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def _log(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    a = math.acos(c)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return v * (a / (2 * math.sin(a)) if a > 1e-6 else 0.5)


# (retract [m] behind the goal along the hand's approach axis, rise [m], warp of the IK's starting line)
HAND_VARIANTS = ((0.15, 0.03, 2.0), (0.30, 0.03, 2.0))


# ---------------------------------------------------------------------------------------------- the cascade

class HybridOptimizer:
    def __init__(self, robot, use_compile=True):
        self.robot = robot
        self.use_compile = use_compile
        self._opt = {}
        self._ik = {}

    def _optimizer(self, K, T):
        if (K, T) not in self._opt:
            self._opt[(K, T)] = BatchTrajOpt(self.robot, K, T, use_compile=self.use_compile)
        return self._opt[(K, T)]

    def _ik_solver(self, side, active, B):
        key = (side, tuple(active), B)
        if key not in self._ik:
            self._ik[key] = IKSolver(self.robot, side, active, B)
        return self._ik[key]

    def hand_seeds(self, start, goal, T, active):
        """Seeds whose moving hand comes in along its approach axis, from behind and above the goal (one per
        HAND_VARIANTS). The arm whose hand moves farther is used; None if no hand moves 5 cm or more."""
        r = self.robot
        q2 = torch.as_tensor(np.stack([start, goal]), dtype=r.dtype, device=r.device)
        best, side = 0.05, None
        poses = {}
        for s, joints in ARMS.items():
            if not set(joints) & set(active):
                continue
            Tq = r.tcp_poses(q2, s).cpu().numpy()
            poses[s] = Tq
            moved = float(np.linalg.norm(Tq[1, :3, 3] - Tq[0, :3, 3]))
            if moved >= best:
                best, side = moved, s
        if side is None:
            return []
        Tq = poses[side]
        ps, pg, Rs, Rg = Tq[0, :3, 3], Tq[1, :3, 3], Tq[0, :3, :3], Tq[1, :3, :3]
        w = _log(Rs.T @ Rg)
        u = np.linspace(0, 1, T)
        targets_p, targets_R, seeds = [], [], []
        for retract, rise, warp in HAND_VARIANTS:
            via = pg - retract * Rg[:, 2] + np.array([0.0, 0.0, rise])
            corners = np.array([ps, via, pg])
            seg = np.linalg.norm(np.diff(corners, axis=0), axis=1)
            s = np.r_[0, np.cumsum(seg)] / max(seg.sum(), 1e-9)
            targets_p.append(np.stack([np.interp(u, s, corners[:, j]) for j in range(3)], 1))
            uo = np.clip(u / max(s[1], 1e-9), 0, 1)
            targets_R.append(np.stack([Rs @ _rodrigues(x * w) for x in uo]))
            seeds.append(start + np.minimum(1.0, warp * u)[:, None] * (goal - start))
        ik_active = [k for k in active if k in ARMS[side] or k == LIFT or k in BASE]
        B = len(HAND_VARIANTS) * T
        q = self._ik_solver(side, ik_active, B).run(np.concatenate(seeds), np.concatenate(targets_p),
                                                     np.concatenate(targets_R))
        q = q.reshape(len(HAND_VARIANTS), T, DOF)
        q[:, 0], q[:, -1] = start, goal
        return list(q)

    def _valid(self, q, quality):
        order = np.argsort(quality)
        return [q[k] for k in order if self.robot.path_valid(q[k])]

    def plan(self, start, goal, active, floor_plan=None, rng=None, deadline=None):
        """Candidate paths [T, DOF], best first, that pass this model's dense check (empty if none), and the
        stage. floor_plan: (blocked [nx, ny], lo [2], cell size) for the base route."""
        rng = rng or np.random.default_rng(0)
        r = self.robot
        drive = float(np.linalg.norm(goal[:2] - start[:2]))
        T = T_LONG if drive > LONG_DRIVE else T_SHORT
        base_moves = any(k in active for k in BASE[:2]) and drive > 1e-3
        first = None
        if base_moves and floor_plan is not None:
            blocked, lo, res = floor_plan
            first = route_seed(blocked, lo, res, start, goal, T)
        if first is None:
            first = straight(start, goal, T)
        q, quality = self._optimizer(1, T).optimize(first[None], start, goal)
        out = self._valid(q, quality)
        if out:
            return out, "1 seed"
        if deadline is not None and time.monotonic() > deadline:
            return [], "1 seed (out of time)"
        seeds = [straight(start, goal, T)]
        seeds += self.hand_seeds(start, goal, T, active)
        seeds.append(tuck_seed(start, goal, np.clip(r.default, r.lower, r.upper), T))
        while len(seeds) < 4:
            seeds.append(via_seed(start, goal, rng, r, T))
        q, quality = self._optimizer(4, T).optimize(np.stack(seeds[:4]), start, goal)
        return self._valid(q, quality), "4 seeds"
