"""Plan between the SRDF's named poses with Walkie's cuRobo model, without ROS.

A check that the model works: both arms with the lift, then the left arm with
the lift while the right arm holds still. Run it in the curobo environment,
after build-model:

    pixi run -m manipulate/curobo plan-test

Exits with status 1 if a plan fails.
"""
import argparse
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import torch
import yaml

from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
from curobo.types import JointState

CUROBO_DIR = Path(__file__).resolve().parents[1]
GROUP = "both_arms_lift"
# TrajOpt plans about 80 time steps of at most this length. cuRobo's default,
# 0.2 s, allows about 16 s: less than a full lift move takes at 0.03 m/s.
MAX_TRAJECTORY_DT = 0.4
INTERPOLATION_DT = 0.025
# cuRobo checks joint limits with no tolerance, so a state at a limit (the lift
# at its top, 0.7435 m, in most SRDF poses) fails after float32 rounding.
LIMIT_MARGIN = 1e-4
# cuRobo needs a scene; this box is far from the robot.
SCENE = {"cuboid": {"far_box": {"dims": [0.1, 0.1, 0.1], "pose": [5.0, 5.0, 0.05, 1, 0, 0, 0]}}}


def named_states(srdf: Path) -> dict:
    states = {}
    for state in ET.parse(srdf).getroot().iter("group_state"):
        if state.get("group") == GROUP:
            states[state.get("name")] = {j.get("name"): float(j.get("value"))
                                         for j in state.iter("joint")}
    return states


class Planner:
    def __init__(self, model: Path, tool_frames: list, hold: dict = None):
        data = yaml.safe_load(model.read_text())
        kinematics = data.get("robot_cfg", data)["kinematics"]
        kinematics["tool_frames"] = list(tool_frames)
        kinematics["lock_joints"] = {**(kinematics.get("lock_joints") or {}), **(hold or {})}
        config = MotionPlannerCfg.create(
            robot={"kinematics": kinematics}, scene_model=SCENE, collision_cache={"cuboid": 8},
            graph_planner_algorithm="rrt", interpolation_dt=INTERPOLATION_DT,
            interpolation_buffer_size=int(85 * MAX_TRAJECTORY_DT / INTERPOLATION_DT) + 100)
        # MotionPlannerCfg.create (cuRobo 0.9.0) does not pass this on.
        config.trajopt_solver_config.maximum_trajectory_dt = MAX_TRAJECTORY_DT
        self.planner = MotionPlanner(config)
        self.names = list(self.planner.joint_names)
        self.limits = self.planner.kinematics.config.kinematics_config.joint_limits
        start = time.perf_counter()
        self.planner.warmup(enable_graph=True, num_warmup_iterations=5)
        print(f"\nplanner for {' and '.join(tool_frames)}: {len(self.names)} joints, "
              f"warm-up {time.perf_counter() - start:.0f} s")

    def state(self, values: dict) -> JointState:
        missing = [j for j in self.names if j not in values]
        if missing:
            sys.exit(f"named state lacks {missing}")
        q = self.planner.default_joint_state.position.new_tensor([[values[j] for j in self.names]])
        lower, upper = self.limits.position[0], self.limits.position[1]
        q = torch.minimum(torch.maximum(q, lower + LIMIT_MARGIN), upper - LIMIT_MARGIN)
        return JointState.from_position(q, joint_names=self.names)

    def run(self, label: str, start: dict, goal: dict, joint_goal: bool = False) -> bool:
        """Plan to the hand poses of goal, or with joint_goal to the joint values themselves."""
        p = self.planner
        start_state, goal_state = self.state(start), self.state(goal)
        if joint_goal:
            target, plan = goal_state, p.plan_cspace
        else:
            target, plan = p.compute_kinematics(goal_state).tool_poses.as_goal(), p.plan_pose
        times, result, ok = [], None, False
        for _ in range(3):  # the first call after warm-up can be slower
            torch.cuda.synchronize()
            t = time.perf_counter()
            result = plan(target, start_state, max_attempts=5)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - t) * 1000)
            ok = result is not None and bool(result.success.any())
        print(f"{label}: {'planned' if ok else 'FAILED'} in "
              f"{'/'.join(f'{t:.0f}' for t in times)} ms (three runs)")
        if ok:
            self.report(result, goal_state, joint_goal)
        return ok

    def report(self, result, goal_state: JointState, joint_goal: bool) -> None:
        traj = result.get_interpolated_plan()
        names = list(traj.joint_names or self.names)
        pos = traj.position
        while pos.ndim > 2:
            pos = pos[0]
        pos = pos[:, [names.index(j) for j in self.names]]
        moving = (pos[1:] - pos[:-1]).abs().amax(dim=-1) > 1e-6
        steps = int(moving.nonzero().max()) + 2 if bool(moving.any()) else 1
        pos = pos[:steps]
        vel = (pos[1:] - pos[:-1]) / INTERPOLATION_DT
        acc = (vel[1:] - vel[:-1]) / INTERPOLATION_DT
        print(f"    duration {(steps - 1) * INTERPOLATION_DT:.1f} s")
        vmax, amax = self.limits.velocity[1], self.limits.acceleration[1]
        if "lift_joint" in self.names:
            i = self.names.index("lift_joint")
            lift = pos[:, i]
            print(f"    lift {float(lift[0]):.3f} -> {float(lift[-1]):.3f} m "
                  f"(between {float(lift.min()):.3f} and {float(lift.max()):.3f}), "
                  f"top speed {float(vel[:, i].abs().max()):.3f} m/s "
                  f"(limit {float(vmax[i]):.3f}), "
                  f"top acceleration {float(acc[:, i].abs().max()):.3f} m/s^2 "
                  f"(limit {float(amax[i]):.3f})")
        arm = [i for i, j in enumerate(self.names) if j != "lift_joint"]
        print(f"    arms: top acceleration {float(acc[:, arm].abs().max()):.2f} rad/s^2 "
              f"(limit {float(amax[arm].min()):.2f})")
        end = JointState.from_position(pos[-1:].clone(), joint_names=self.names)
        got = self.planner.compute_kinematics(end).tool_poses.position
        want = self.planner.compute_kinematics(goal_state).tool_poses.position
        error = f"    hand position error {float((got - want).norm(dim=-1).max()) * 1000:.1f} mm"
        if joint_goal:
            joint_error = (pos[-1] - goal_state.position[0]).abs().max()
            error += f", largest joint error {float(joint_error):.4f}"
        print(error)

    def destroy(self) -> None:
        self.planner.destroy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, default=CUROBO_DIR / "build/walkie.yml")
    parser.add_argument("--srdf", type=Path, default=CUROBO_DIR / "build/walkie.srdf")
    args = parser.parse_args()
    states = named_states(args.srdf)
    results = []

    both = Planner(args.model, ["openarm_left_hand", "openarm_right_hand"])
    home = states["home"]
    for goal in ("hands_up", "tray", "basket"):
        results.append(both.run(f"both arms + lift: home -> {goal}", home, states[goal]))
    results.append(both.run("both arms + lift: basket -> home, joint goal",
                            states["basket"], home, joint_goal=True))
    both.destroy()

    # Left arm and lift; the right arm holds the standby pose it has in pre-place and basket.
    right = {j: v for j, v in states["standby"].items() if j.startswith("openarm_right_")}
    start = {**home, **right}
    left = Planner(args.model, ["openarm_left_hand"], hold=right)
    for goal in ("pre-place", "basket"):
        label = f"left arm + lift, right arm held: -> {goal}"
        results.append(left.run(label, start, states[goal]))
    left.destroy()

    print(f"\n{sum(results)} of {len(results)} plans succeeded")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":  # cuRobo's torch.compile starts worker processes
    main()
