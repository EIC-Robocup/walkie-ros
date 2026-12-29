"""Stand-in for the lift motor's driver: no CAN. Current rises 1.5 s into the homing move."""
import os
import time
from types import SimpleNamespace


class TMotorManager_servo_can:
    def __init__(self, motor_type="", motor_ID=0):
        self.ID = motor_ID
        self._command = SimpleNamespace(velocity=0)
        self._canman = SimpleNamespace(comm_can_set_origin=lambda *_: None)
        self._since = None
        self._motor_state = SimpleNamespace(velocity=0.0)
        self._sent = []
        self._jam = bool(os.environ.get("FAKE_LIFT_JAM"))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def update(self):
        now = time.time()
        self._sent = [t for t in self._sent if now - t < 0.05] + [now]
        if len(self._sent) > 40:
            print("FAKE LIFT: flooded", flush=True)
        self._motor_state.velocity = 0.0 if self._jam else float(self._command.velocity)
        homing = self._command.velocity < 0 and not self._jam
        self._since = (self._since or time.time()) if homing else None

    def get_current_qaxis_amps(self):
        return 1.0 if self._since and time.time() - self._since > 1.5 else 0.1

    def get_motor_angle_radians(self):
        return 0.0

    def get_motor_torque_newton_meters(self):
        return 0.0

    def set_output_angle_radians(self, *_):
        pass

    def enter_velocity_control(self):
        pass

    enter_position_velocity_control = enter_idle_mode = enter_velocity_control
