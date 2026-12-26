import sys
def arm(side, kp, init):
    links, joints, ctrl = [], [], []
    parent = "base_link"
    for i in range(1, 8):
        ln = f"openarm_{side}_link{i}"
        links.append(f'<link name="{ln}"/>')
        joints.append(f'<joint name="openarm_{side}_joint{i}" type="revolute"><parent link="{parent}"/><child link="{ln}"/>'
                      f'<axis xyz="0 0 1"/><limit lower="-2.5" upper="2.5" effort="40" velocity="5"/></joint>')
        cmds = "".join(f'<command_interface name="{n}"/>' for n in ("position", "velocity", "effort"))
        if kp:
            cmds += '<command_interface name="kp"><param name="initial_value">100.0</param></command_interface>'
            cmds += '<command_interface name="kd"><param name="initial_value">2.0</param></command_interface>'
        q0 = 0.0 if (init == "silent" and i == 3) else 0.1 * i
        ctrl.append(f'<joint name="openarm_{side}_joint{i}">{cmds}'
                    f'<state_interface name="position"><param name="initial_value">{q0}</param></state_interface>'
                    f'<state_interface name="velocity"/></joint>')
        parent = ln
    hw = (f'<ros2_control name="openarm_{side}_hw" type="system"><hardware><plugin>mock_components/GenericSystem</plugin>'
          f'</hardware>{"".join(ctrl)}</ros2_control>')
    return "".join(links), "".join(joints), hw
left_init = sys.argv[1] if len(sys.argv) > 1 else "ok"
L = arm("left", True, left_init); R = arm("right", False, "ok")
print(f'<?xml version="1.0"?><robot name="mockwalkie"><link name="base_link"/>{L[0]}{R[0]}{L[1]}{R[1]}{L[2]}{R[2]}</robot>')
