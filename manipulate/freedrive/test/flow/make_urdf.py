import sys

from walkie_freedrive.payload import ArmGravity

PAYLOAD_KG = 0.6     # what the efforts of the left arm show with "payload"


def arm(side, kp, init):
    links, joints, ctrl = [], [], []
    parent = "base_link"
    for i in range(1, 8):
        ln = f"openarm_{side}_link{i}"
        links.append(f'<link name="{ln}"><inertial><mass value="0.5"/><origin xyz="0.02 0 0.04"/>'
                     '<inertia ixx="0.001" iyy="0.001" izz="0.001" ixy="0" ixz="0" iyz="0"/></inertial></link>')
        axis = ("0 1 0", "1 0 0", "0 0 1")[i % 3]
        joints.append(f'<joint name="openarm_{side}_joint{i}" type="revolute"><parent link="{parent}"/><child link="{ln}"/>'
                      f'<origin xyz="0 0 0.1"/><axis xyz="{axis}"/><limit lower="-2.5" upper="2.5" effort="40" velocity="5"/></joint>')
        cmds = "".join(f'<command_interface name="{n}"/>' for n in ("position", "velocity", "effort"))
        if kp:
            cmds += '<command_interface name="kp"><param name="initial_value">100.0</param></command_interface>'
            cmds += '<command_interface name="kd"><param name="initial_value">2.0</param></command_interface>'
        q0 = 0.0 if (init == "silent" and i == 3) else 0.1 * i
        ctrl.append(f'<joint name="openarm_{side}_joint{i}">{cmds}'
                    f'<state_interface name="position"><param name="initial_value">{q0}</param></state_interface>'
                    f'<state_interface name="velocity"/>EFFORT{i}</joint>')
        parent = ln
    if kp:   # gripper at 20 mm, already squeezing with 1 N.m
        fj = f"openarm_{side}_finger_joint1"
        links.append(f'<link name="openarm_{side}_finger"/>')
        joints.append(f'<joint name="{fj}" type="prismatic"><parent link="{parent}"/><child link="openarm_{side}_finger"/>'
                      f'<axis xyz="0 1 0"/><limit lower="0" upper="0.044" effort="40" velocity="5"/></joint>')
        ctrl.append(f'<joint name="{fj}"><command_interface name="position"/><command_interface name="effort"/>'
                    '<command_interface name="kp"><param name="initial_value">5.0</param></command_interface>'
                    '<command_interface name="kd"><param name="initial_value">0.1</param></command_interface>'
                    '<state_interface name="position"><param name="initial_value">0.02</param></state_interface>'
                    '<state_interface name="velocity"/>'
                    '<state_interface name="effort"><param name="initial_value">1.0</param></state_interface></joint>')
    links.append(f'<link name="openarm_{side}_hand"/>')
    joints.append(f'<joint name="openarm_{side}_hand_joint" type="fixed"><parent link="{parent}"/>'
                  f'<child link="openarm_{side}_hand"/><origin xyz="0 0 0.1"/></joint>')
    tau = [0.0] * 7
    if init == "payload":
        names = [f"openarm_{side}_joint{i}" for i in range(1, 8)]
        q = {n: 0.1 * i for i, n in enumerate(names, 1)}
        model = ArmGravity(f'<robot name="r"><link name="base_link"/>{"".join(links)}{"".join(joints)}</robot>', names)
        tau = model.torque(q) + PAYLOAD_KG * model.per_kg(q, f"openarm_{side}_hand", [0.0, 0.0, 0.04])
    for i in range(1, 8):
        ctrl[i - 1] = ctrl[i - 1].replace(
            f"EFFORT{i}", f'<state_interface name="effort"><param name="initial_value">{tau[i - 1]}</param></state_interface>')
    hw = (f'<ros2_control name="openarm_{side}_hw" type="system"><hardware><plugin>mock_components/GenericSystem</plugin>'
          f'</hardware>{"".join(ctrl)}</ros2_control>')
    return "".join(links), "".join(joints), hw
left_init = sys.argv[1] if len(sys.argv) > 1 else "ok"
L = arm("left", True, left_init); R = arm("right", False, "ok")
print(f'<?xml version="1.0"?><robot name="mockwalkie"><link name="base_link"/>{L[0]}{R[0]}{L[1]}{R[1]}{L[2]}{R[2]}</robot>')
