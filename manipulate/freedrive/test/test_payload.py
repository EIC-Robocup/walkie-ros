"""payload.py: weighing a held object from joint torques, on a planar 2-joint arm."""
import math

import pytest

from walkie_freedrive.payload import G, ArmGravity, estimate

JOINTS = ["j1", "j2"]
URDF = """<robot name="r"><link name="base"/>
<link name="a"><inertial><mass value="2"/><origin xyz="0.2 0 0"/></inertial></link>
<link name="b"><inertial><mass value="1"/><origin xyz="0.1 0 0"/></inertial></link><link name="hand"/>
<joint name="j1" type="revolute"><parent link="base"/><child link="a"/><axis xyz="0 -1 0"/></joint>
<joint name="j2" type="revolute"><parent link="a"/><child link="b"/><origin xyz="0.4 0 0"/><axis xyz="0 -1 0"/></joint>
<joint name="h" type="fixed"><parent link="b"/><child link="hand"/><origin xyz="0.3 0 0"/></joint></robot>"""
MODEL = ArmGravity(URDF, JOINTS)
OUT = {"j1": 0.0, "j2": 0.0}                 # stretched out horizontally
DOWN = {"j1": -math.pi / 2, "j2": 0.0}


def weigh(q, effort, friction=(0.1, 0.1)):
    return estimate(MODEL, q, effort, friction, "hand", [0.1, 0, 0], 2.0)


def test_gravity_by_hand():
    assert MODEL.torque(OUT) == pytest.approx([G * (2 * 0.2 + 1 * 0.5), G * 0.1])
    assert MODEL.per_kg(OUT, "hand", [0.1, 0, 0]) == pytest.approx([G * 0.8, G * 0.4])


@pytest.mark.parametrize("mass", [0.1, 0.5, 1.5])
def test_finds_the_mass(mass):
    q = {"j1": 0.3, "j2": 0.4}
    p = weigh(q, MODEL.torque(q) + mass * MODEL.per_kg(q, "hand", [0.1, 0, 0]))
    assert p.mass == pytest.approx(mass) and not p.reason


def test_scale_corrects_the_mass():
    effort = MODEL.torque(OUT) + 0.3 * MODEL.per_kg(OUT, "hand", [0.1, 0, 0])
    assert estimate(MODEL, OUT, effort, (0.1, 0.1), "hand", [0.1, 0, 0], 2.0, 1.67).mass == pytest.approx(0.501)


def test_friction_stays_inside_the_uncertainty():
    p = weigh(OUT, MODEL.torque(OUT) + 0.5 * MODEL.per_kg(OUT, "hand", [0.1, 0, 0]) + [0.1, -0.1])
    assert abs(p.mass - 0.5) < 2 * p.std < 0.2


def test_nothing_is_compensated_when_unsure():
    assert weigh(OUT, MODEL.torque(OUT)).mass == 0.0
    assert "straight" in weigh(DOWN, MODEL.torque(DOWN) + [3.0, 3.0]).reason
    assert "touching" in weigh(OUT, MODEL.torque(OUT) + [-10.0, 6.0]).reason
    assert "payload_max" in weigh(OUT, MODEL.torque(OUT) + 3 * MODEL.per_kg(OUT, "hand", [0.1, 0, 0])).reason
