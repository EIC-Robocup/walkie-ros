#!/usr/bin/env python3
"""
Head IMU Corrector Node.

Reads pitch from the head-mounted camera IMU (e.g. /zed_head/zed_node/imu/data)
and corrects the head_servo_joint state so that robot TF and point clouds
accurately reflect physical ground and obstacle positions.

In 'command' mode the angle is sent to head_servo_controller, whose joint runs on
mock_components/GenericSystem, so joint_broad stays the only /joint_states
publisher. Do not use 'command' mode with a real head servo: the measured angle
would become the servo goal and the head would drift.
"""

import math
import time
from typing import Optional

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Float32MultiArray, Float64MultiArray
import tf2_ros


def quat_to_pitch(qx: float, qy: float, qz: float, qw: float) -> float:
    """Extract pitch (rotation around Y-axis) from quaternion in radians."""
    sinp = 2.0 * (qw * qy - qz * qx)
    if abs(sinp) >= 1.0:
        return math.copysign(math.pi / 2.0, sinp)
    return math.asin(sinp)


class HeadImuCorrectorNode(Node):
    def __init__(self):
        super().__init__("head_imu_corrector")

        # Declare parameters
        self.declare_parameter("mode", "relay")  # 'relay', 'monitor', 'standalone', or 'command'
        self.declare_parameter("imu_topic", "/zed_head/zed_node/imu/data")
        self.declare_parameter("joint_states_in", "/joint_states_raw")
        self.declare_parameter("joint_states_out", "/joint_states")
        self.declare_parameter("joint_name", "head_servo_joint")
        self.declare_parameter("command_topic", "/head_servo_controller/commands")
        self.declare_parameter("urdf_origin_offset", 0.157079633)  # default 0.1571 rad (~9.0 deg) in URDF
        self.declare_parameter("additional_offset", 0.0)          # fine tuning offset
        self.declare_parameter("filter_alpha", 0.15)              # EMA smoothing factor [0.01, 1.0]
        self.declare_parameter("max_accel_deviation", 1.8)        # m/s^2 deviation from 9.81 m/s^2
        self.declare_parameter("min_joint_limit", -0.785398)      # -45 deg
        self.declare_parameter("max_joint_limit", 1.047198)       # +60 deg
        self.declare_parameter("use_orientation_quat", True)
        self.declare_parameter("use_base_pitch", True)
        self.declare_parameter("publish_rate", 50.0)              # Hz for standalone and command modes
        self.declare_parameter("debug_topic", "/head_imu/debug")

        # Fetch parameter values
        self.mode = str(self.get_parameter("mode").value).lower()
        self.imu_topic = str(self.get_parameter("imu_topic").value)
        self.joint_states_in = str(self.get_parameter("joint_states_in").value)
        self.joint_states_out = str(self.get_parameter("joint_states_out").value)
        self.joint_name = str(self.get_parameter("joint_name").value)
        self.command_topic = str(self.get_parameter("command_topic").value)
        self.urdf_origin_offset = float(self.get_parameter("urdf_origin_offset").value)
        self.additional_offset = float(self.get_parameter("additional_offset").value)
        self.filter_alpha = float(self.get_parameter("filter_alpha").value)
        self.max_accel_dev = float(self.get_parameter("max_accel_deviation").value)
        self.min_limit = float(self.get_parameter("min_joint_limit").value)
        self.max_limit = float(self.get_parameter("max_joint_limit").value)
        self.use_quat = bool(self.get_parameter("use_orientation_quat").value)
        self.use_base_pitch = bool(self.get_parameter("use_base_pitch").value)
        self.publish_rate = float(self.get_parameter("publish_rate").value)
        self.debug_topic = str(self.get_parameter("debug_topic").value)

        # State variables
        self.filtered_camera_pitch: Optional[float] = None
        self.last_raw_camera_pitch: Optional[float] = None
        self.last_motor_joint_pos: Optional[float] = None
        self.corrected_joint_pos: Optional[float] = None
        self.last_imu_time: float = 0.0

        # TF buffer for base pitch lookup
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # QoS for sensor data
        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )

        joint_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        # Subscribers
        self.sub_imu = self.create_subscription(
            Imu, self.imu_topic, self._imu_callback, sensor_qos
        )
        self.sub_joints = self.create_subscription(
            JointState, self.joint_states_in, self._joint_callback, joint_qos
        )

        # Publishers
        if self.mode in ("relay", "standalone"):
            self.pub_joints = self.create_publisher(
                JointState, self.joint_states_out, joint_qos
            )
        else:
            self.pub_joints = None

        self.pub_command = None
        if self.mode == "command":
            self.pub_command = self.create_publisher(
                Float64MultiArray, self.command_topic, joint_qos
            )

        self.pub_debug = self.create_publisher(
            Float32MultiArray, self.debug_topic, 10
        )

        # Timer for standalone publishing or periodic debug logging
        self.timer = self.create_timer(1.0 / self.publish_rate, self._timer_callback)
        self.log_timer = self.create_timer(1.0, self._log_diagnostics)

        self.get_logger().info(
            f"Head IMU Corrector started in '{self.mode}' mode.\n"
            f"  IMU: {self.imu_topic}\n"
            f"  Joint In: {self.joint_states_in} -> Out: {self.command_topic if self.mode == 'command' else self.joint_states_out}\n"
            f"  URDF origin offset: {self.urdf_origin_offset:.4f} rad ({math.degrees(self.urdf_origin_offset):.2f} deg)\n"
            f"  Additional offset: {self.additional_offset:.4f} rad ({math.degrees(self.additional_offset):.2f} deg)"
        )

    def _get_base_pitch(self) -> float:
        """Returns the pitch of base_link relative to odom (gravity aligned), or 0.0 if unavailable."""
        if not self.use_base_pitch:
            return 0.0
        try:
            t = self.tf_buffer.lookup_transform("odom", "base_link", rclpy.time.Time())
            r = t.transform.rotation
            return quat_to_pitch(r.x, r.y, r.z, r.w)
        except Exception:
            return 0.0

    def _imu_callback(self, msg: Imu):
        # 1. Check linear acceleration magnitude to filter out dynamic acceleration spikes
        ax = msg.linear_acceleration.x
        ay = msg.linear_acceleration.y
        az = msg.linear_acceleration.z
        acc_norm = math.sqrt(ax * ax + ay * ay + az * az)

        # Gravity is ~9.81 m/s^2. If linear acceleration deviates significantly, skip this sample
        if abs(acc_norm - 9.80665) > self.max_accel_dev and acc_norm > 0.1:
            return

        # 2. Extract pitch
        raw_pitch = None
        if self.use_quat and (msg.orientation.w != 0.0 or msg.orientation.x != 0.0):
            # Use fused orientation from ZED IMU
            raw_pitch = quat_to_pitch(
                msg.orientation.x,
                msg.orientation.y,
                msg.orientation.z,
                msg.orientation.w,
            )
        else:
            # Fallback to gravity vector: atan2(-ax, az)
            raw_pitch = math.atan2(-ax, az)

        self.last_raw_camera_pitch = raw_pitch
        self.last_imu_time = time.time()

        # 3. Low-pass filter (Exponential Moving Average)
        if self.filtered_camera_pitch is None:
            self.filtered_camera_pitch = raw_pitch
        else:
            self.filtered_camera_pitch = (
                (1.0 - self.filter_alpha) * self.filtered_camera_pitch
                + self.filter_alpha * raw_pitch
            )

        # 4. Compensate for base pitch (if robot is on an incline)
        base_pitch = self._get_base_pitch()
        cam_rel_base = self.filtered_camera_pitch - base_pitch

        # 5. Compute the required joint position so TF matches physical camera pitch
        # In URDF: TF_pitch = urdf_origin_offset + joint_position
        # Therefore: joint_position = cam_rel_base - urdf_origin_offset + additional_offset
        computed_joint = cam_rel_base - self.urdf_origin_offset + self.additional_offset

        # Clamp to joint physical limits
        self.corrected_joint_pos = max(self.min_limit, min(self.max_limit, computed_joint))

    def _joint_callback(self, msg: JointState):
        """Processes incoming joint states (Mode: relay or monitor)."""
        if self.joint_name in msg.name:
            idx = msg.name.index(self.joint_name)
            self.last_motor_joint_pos = msg.position[idx]

        if self.mode == "relay" and self.pub_joints is not None:
            # Construct outgoing JointState
            out_msg = JointState()
            out_msg.header = msg.header
            out_msg.name = list(msg.name)
            out_msg.position = list(msg.position)
            out_msg.velocity = list(msg.velocity)
            out_msg.effort = list(msg.effort)

            if self.joint_name in out_msg.name and self.corrected_joint_pos is not None:
                idx = out_msg.name.index(self.joint_name)
                # Overwrite head_servo_joint with IMU-corrected angle
                out_msg.position[idx] = self.corrected_joint_pos

            self.pub_joints.publish(out_msg)

    def _timer_callback(self):
        # Publish debug topic
        if self.corrected_joint_pos is not None:
            dbg = Float32MultiArray()
            # [raw_pitch, filtered_pitch, motor_joint, corrected_joint, joint_error]
            motor = self.last_motor_joint_pos if self.last_motor_joint_pos is not None else 0.0
            error = self.corrected_joint_pos - motor
            dbg.data = [
                float(self.last_raw_camera_pitch or 0.0),
                float(self.filtered_camera_pitch or 0.0),
                float(motor),
                float(self.corrected_joint_pos),
                float(error),
            ]
            self.pub_debug.publish(dbg)

        # If in standalone mode, publish head_servo_joint periodically
        if self.mode == "standalone" and self.pub_joints is not None and self.corrected_joint_pos is not None:
            msg = JointState()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.name = [self.joint_name]
            msg.position = [self.corrected_joint_pos]
            msg.velocity = [0.0]
            msg.effort = [0.0]
            self.pub_joints.publish(msg)

        # In command mode, drive the mock joint; joint_broad then reports the angle
        if self.pub_command is not None and self.corrected_joint_pos is not None:
            self.pub_command.publish(Float64MultiArray(data=[self.corrected_joint_pos]))

    def _log_diagnostics(self):
        if self.corrected_joint_pos is None:
            self.get_logger().warn(
                f"Waiting for IMU data on {self.imu_topic}...",
                throttle_duration_sec=5.0,
            )
            return

        motor = self.last_motor_joint_pos
        motor_str = f"{motor:.4f} rad ({math.degrees(motor):.2f}°)" if motor is not None else "N/A"
        corr_deg = math.degrees(self.corrected_joint_pos)
        cam_deg = math.degrees(self.filtered_camera_pitch or 0.0)

        err_str = ""
        if motor is not None:
            err = self.corrected_joint_pos - motor
            err_str = f" | Offset/Error: {math.degrees(err):+.2f}° ({err:+.4f} rad)"

        self.get_logger().info(
            f"[IMU Pitch: {cam_deg:.2f}°] Motor: {motor_str} -> Corrected Joint: {self.corrected_joint_pos:.4f} rad ({corr_deg:.2f}°){err_str}"
        )


def main(args=None):
    rclpy.init(args=args)
    node = HeadImuCorrectorNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
