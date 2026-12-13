"""Build Walkie's cuRobo robot model, build/walkie.yml.

Reads build/walkie.urdf and build/walkie.srdf, exported from the main workspace
with xacro (see docs/guides/curobo.md), MoveIt's joint_limits.yaml, and the
meshes of the description package. Run it in the curobo environment:

    pixi run -m manipulate/curobo build-model

1. Write build/walkie_planning.urdf: no ros2_control or Gazebo tags, fixed
   wheels, MoveIt's position and velocity limits, mesh paths relative to the
   description package.
2. Fit collision spheres with cuRobo's robot builder (build/walkie_spheres.yml).
3. Refit links whose automatic fit is poor, skip the link pairs the SRDF skips,
   start from the SRDF's home pose, use MoveIt's acceleration limits.
"""
import argparse
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import torch
import yaml

CUROBO_DIR = Path(__file__).resolve().parents[1]
REPO = CUROBO_DIR.parents[1]
JOINT_LIMITS = REPO / "manipulate/openarm_bimanual_moveit_config/config/joint_limits.yaml"
DESCRIPTION = REPO / "description"
MESH_PREFIX = "package://walkie_description/"
TOOL_FRAMES = ["openarm_left_hand", "openarm_right_hand"]
HOME_GROUP = "both_arms_lift"

# Joints the model holds still: the head servo, and both grippers open.
LOCKED = {"head_servo_joint": 0.0,
          "openarm_left_finger_joint1": 0.044, "openarm_right_finger_joint1": 0.044}
# IK and the graph planner weigh lift motion this much more than arm motion
# (cuRobo's default is 1 for every joint). The lift moves at 0.03 m/s, so an IK
# solution at another lift height costs seconds.
LIFT_WEIGHT = 30.0
# Links refitted from their collision geometry, with these settings.
REFIT = {
    # The automatic fit uses the visual mesh: about 60 tiny spheres covering 3%.
    "openarm_left_wristcam_bracket": {"num_spheres": 4},
    "openarm_right_wristcam_bracket": {"num_spheres": 4},
    # The lift carriage and the base with its mast: the automatic fit covers 69% and 45%.
    "lift_link": {},
    # Many small spheres, so they stick out of the mast's boxes as little as possible.
    "base_link": {"num_spheres": 160, "protrusion_weight": 300.0},
}
# The SRDF's hands_up, tray, pre-place and basket poses put the elbows 4-15 mm
# from the mast's collision boxes. Spheres cannot keep that clearance, so skip
# the mast against the elbows, as the SRDF already does against the upper arms.
EXTRA_IGNORE = {"base_link": ["openarm_left_link4", "openarm_right_link4"]}


def make_planning_urdf(src: Path, dst: Path, limits: dict) -> None:
    """Write a URDF that cuRobo can load, with MoveIt's joint limits."""
    tree = ET.parse(src)
    robot = tree.getroot()
    for tag in ("ros2_control", "gazebo"):
        for element in robot.findall(tag):
            robot.remove(element)
    for joint in robot.findall("joint"):
        name, kind = joint.get("name"), joint.get("type")
        if kind == "continuous":  # the omni wheels, which the planner does not move
            joint.set("type", "fixed")
            for tag in ("axis", "limit", "dynamics"):
                for element in joint.findall(tag):
                    joint.remove(element)
            continue
        limit = joint.find("limit")
        if kind == "fixed" or limit is None:
            continue
        moveit = limits.get(name, {})
        for key, attribute in (("min_position", "lower"), ("max_position", "upper")):
            if key in moveit:
                limit.set(attribute, str(moveit[key]))
        if moveit.get("has_velocity_limits") and "max_velocity" in moveit:
            limit.set("velocity", str(moveit["max_velocity"]))
        # cuRobo rejects a zero velocity limit, which the head servo has.
        if float(limit.get("velocity", "0")) <= 0:
            limit.set("velocity", "1.0")
        if float(limit.get("effort", "0")) <= 0:
            limit.set("effort", "10.0")
    for mesh in robot.iter("mesh"):
        filename = mesh.get("filename", "")
        if not filename.startswith(MESH_PREFIX):
            sys.exit(f"{src}: mesh outside walkie_description: {filename}")
        mesh.set("filename", filename[len(MESH_PREFIX):])
    tree.write(dst, xml_declaration=True, encoding="utf-8")


def srdf_state(srdf: ET.Element, name: str, group: str) -> dict:
    for state in srdf.iter("group_state"):
        if state.get("name") == name and state.get("group") == group:
            return {j.get("name"): float(j.get("value")) for j in state.iter("joint")}
    sys.exit(f"the SRDF has no group_state {name!r} for group {group!r}")


def srdf_ignores(srdf: ET.Element, links: set) -> dict:
    """The SRDF's disabled collision pairs between links that have collision spheres."""
    ignores = {}
    for pair in srdf.iter("disable_collisions"):
        a, b = pair.get("link1"), pair.get("link2")
        if a in links and b in links:
            ignores.setdefault(a, []).append(b)
    return ignores


def fit_spheres(planning_urdf: Path, out: Path) -> None:
    subprocess.run(
        [sys.executable, "-u", "-m", "curobo.examples.getting_started.build_robot_model",
         "--urdf", str(planning_urdf), "--asset-path", str(DESCRIPTION),
         "--tool-frames", *TOOL_FRAMES, "--output", str(out),
         "--compute-metrics", "--seed", "0", "--no-prune", "--log-level", "info"],
        check=True,
    )


def refine(spheres_yml: Path, srdf: ET.Element, limits: dict, out: Path) -> None:
    from curobo.logging import setup_logger
    from curobo.robot_builder import RobotBuilder

    setup_logger("warning")
    torch.manual_seed(0)
    builder = RobotBuilder.from_config(str(spheres_yml))
    for link, settings in REFIT.items():
        spheres = builder.refit_link_spheres(link, use_collision_mesh=True,
                                             compute_metrics=True, **settings)
        metrics = builder.link_metrics.get(link)
        quality = (f", coverage {metrics.coverage:.0%}, protrusion {metrics.protrusion:.0%}"
                   if metrics else "")
        print(f"refit {link}: {len(spheres)} spheres{quality}")

    # cuRobo 0.9.0 has no public setter for these; compute_collision_matrix
    # below reads the default pose.
    cspace = builder._cspace_config
    names = cspace["joint_names"]
    home = {**{j: 0.0 for j in names}, **LOCKED, **srdf_state(srdf, "home", HOME_GROUP)}
    cspace["default_joint_position"] = [home[j] for j in names]
    for i, joint in enumerate(names):
        moveit = limits.get(joint, {})
        if moveit.get("has_acceleration_limits") and "max_acceleration" in moveit:
            cspace["max_acceleration"][i] = float(moveit["max_acceleration"])
        if joint == "lift_joint":
            cspace["null_space_weight"][i] = LIFT_WEIGHT
            cspace["cspace_distance_weight"][i] = LIFT_WEIGHT

    ignore = srdf_ignores(srdf, set(builder._collision_spheres))
    for link, others in EXTRA_IGNORE.items():
        ignore.setdefault(link, []).extend(others)
    matrix = builder.compute_collision_matrix(prune_collisions=False, custom_ignore=ignore)
    pairs = {tuple(sorted((a, b))) for a, others in matrix.items() for b in (others or [])}
    print(f"self-collision: {len(pairs)} link pairs skipped")
    builder.save(builder.build(), str(out))

    # The builder does not write locked joints.
    data = yaml.safe_load(out.read_text())
    data.get("robot_cfg", data)["kinematics"]["lock_joints"] = dict(LOCKED)
    out.write_text(yaml.safe_dump(data, sort_keys=False, default_flow_style=None))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--build-dir", type=Path, default=CUROBO_DIR / "build",
                        help="folder with walkie.urdf and walkie.srdf; outputs go here too")
    build = parser.parse_args().build_dir.resolve()
    urdf, srdf_path = build / "walkie.urdf", build / "walkie.srdf"
    for path in (urdf, srdf_path):
        if not path.is_file():
            sys.exit(f"{path} is missing: export it with xacro first (docs/guides/curobo.md)")
    limits = yaml.safe_load(JOINT_LIMITS.read_text())["joint_limits"]
    srdf = ET.parse(srdf_path).getroot()

    planning_urdf = build / "walkie_planning.urdf"
    make_planning_urdf(urdf, planning_urdf, limits)
    print(f"wrote {planning_urdf}")
    spheres = build / "walkie_spheres.yml"
    fit_spheres(planning_urdf, spheres)
    model = build / "walkie.yml"
    refine(spheres, srdf, limits, model)
    print(f"wrote {model}")


if __name__ == "__main__":  # cuRobo's torch.compile starts worker processes
    main()
