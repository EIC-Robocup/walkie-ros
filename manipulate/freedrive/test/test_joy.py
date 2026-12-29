"""The joystick button of freedrive.py --joy, and handing back grippers that were left holding."""
from sensor_msgs.msg import Joy

from walkie_freedrive.session import JoyToggle, ReleasedGrippers


def press(toggle, *samples):
    for now, down in samples:
        toggle.update(Joy(buttons=[0, down, 0]), now)
    return toggle.on


def test_each_press_flips():
    t = JoyToggle(1)
    assert press(t, (0.0, 0), (1.0, 1), (1.5, 1), (2.0, 0))          # held: one flip
    assert not press(t, (3.0, 1), (3.5, 0))


def test_ignores_bounce_held_since_before_and_missing_button():
    assert not press(JoyToggle(1), (0.0, 1), (1.0, 1))
    assert press(JoyToggle(1), (0.0, 0), (1.0, 1), (1.05, 0), (1.1, 1))
    assert not press(JoyToggle(9), (0.0, 0), (1.0, 1))


def test_gripper_goes_back_once_it_stays_empty():
    r = ReleasedGrippers()
    r.add(["right"])
    assert r.update(lambda s: "GRIP 1.00 N.m", 0.0) == []
    assert r.update(lambda s: "MOVE", 1.0) == []
    assert r.update(lambda s: "PROBE", 1.5) == []                     # closed onto something again
    assert r.update(lambda s: "MOVE", 2.0) == []
    assert r.update(lambda s: "MOVE", 3.1) == ["right"]
    assert r.update(lambda s: "MOVE", 5.0) == []
