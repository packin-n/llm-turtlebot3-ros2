"""ROS 2 interface to the simulated TurtleBot3 (camera, lidar, odometry, cmd_vel).

Contribution: Chen ZiHan and Qiu Yuxin (joint) - Task 1 integration, Task 3 camera buffer.
Motion primitives and safety layer (Task 4.ii): Qiu Yuxin.

The node is spun in a background thread so that the (blocking) dialogue loop,
Nav2 client and VLM calls never stall sensor callbacks.  All getters are
thread-safe.  The same public API is implemented by mock_robot.MockRobot so
the high-level code can be tested without ROS.

Public API used by the capabilities
  wait_for_fresh_frame(timeout, settle) -> BGR ndarray | None
  hfov, fx                               camera intrinsics
  pose() -> (x, y, yaw)                   odometry frame
  range_in_sector(bearing, half_width)   min lidar range around a bearing
  front_distance(half_width)
  send_velocity(vx, wz) / stop()
  rotate_by(angle, cancel) -> final error [rad]
  drive_forward(distance, stop_range, cancel) -> (travelled, reason)
"""
from __future__ import annotations

import math
import os
import threading
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Twist, TwistStamped
from nav_msgs.msg import Odometry
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, LaserScan

from .world_layout import wrap


def image_to_bgr(msg: Image) -> np.ndarray:
    """sensor_msgs/Image -> BGR ndarray (no cv_bridge dependency)."""
    enc = msg.encoding.lower()
    ch = {'rgb8': 3, 'bgr8': 3, 'rgba8': 4, 'bgra8': 4, 'mono8': 1, '8uc3': 3, '8uc1': 1}.get(enc)
    if ch is None:
        raise ValueError(f'unsupported image encoding {msg.encoding}')
    arr = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step // ch if ch else msg.width, ch)
    arr = arr[:, :msg.width, :]
    if enc in ('rgb8',):
        arr = arr[:, :, ::-1]
    elif enc == 'rgba8':
        arr = arr[:, :, 2::-1]
    elif enc == 'bgra8':
        arr = arr[:, :, :3]
    elif ch == 1:
        arr = np.repeat(arr, 3, axis=2)
    return np.ascontiguousarray(arr)


class RobotInterface(Node):
    def __init__(self, cfg: dict):
        super().__init__('hri_robot_interface',
                         parameter_overrides=[Parameter('use_sim_time', value=cfg.get('use_sim_time', True))])
        self.cfg = cfg
        self._lock = threading.Lock()
        self._frame = None
        self._frame_t = 0.0
        self._frames = 0
        self._scan = None
        self._pose = None
        self.fx = None
        self.hfov = float(cfg.get('camera_hfov', 1.085595))
        self.max_lin = float(cfg.get('max_linear', 0.22))
        self.max_ang = float(cfg.get('max_angular', 1.0))
        self.emergency_range = float(cfg.get('emergency_stop_range', 0.30))
        self.emergency_half_width = math.radians(float(cfg.get('emergency_half_width_deg', 30)))
        self.safety_stops = 0

        topics = cfg.get('topics', {})
        # ---- camera buffer (Task 3) -------------------------------------
        self.create_subscription(Image, topics.get('image', '/camera/image_raw'), self._on_image,
                                 qos_profile_sensor_data)
        self.create_subscription(CameraInfo, topics.get('camera_info', '/camera/camera_info'),
                                 self._on_info, qos_profile_sensor_data)
        # ---- lidar / odometry --------------------------------------------
        self.create_subscription(LaserScan, topics.get('scan', '/scan'), self._on_scan, qos_profile_sensor_data)
        self.create_subscription(Odometry, topics.get('odom', '/odom'), self._on_odom, 10)
        # ---- cmd_vel (Twist on Humble, TwistStamped on Jazzy TB3) --------
        self.cmd_topic = topics.get('cmd_vel', '/cmd_vel')
        self.stamped = self._resolve_stamped(cfg.get('cmd_vel_stamped', 'auto'))
        self.cmd_pub = self.create_publisher(TwistStamped if self.stamped else Twist, self.cmd_topic, 10)
        self.get_logger().info(f'cmd_vel on {self.cmd_topic} as {"TwistStamped" if self.stamped else "Twist"}')

        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self)
        self._spin_thread = threading.Thread(target=self._executor.spin, daemon=True)
        self._spin_thread.start()

    # ------------------------------------------------------------------
    def _resolve_stamped(self, mode) -> bool:
        if isinstance(mode, bool):
            return mode
        if str(mode).lower() in ('true', 'false'):
            return str(mode).lower() == 'true'
        deadline = time.time() + 5.0
        while time.time() < deadline:
            for name, types in self.get_topic_names_and_types():
                if name == self.cmd_topic and types:
                    return any('TwistStamped' in t for t in types)
            time.sleep(0.2)
        return os.environ.get('ROS_DISTRO', 'jazzy') != 'humble'

    def _on_image(self, msg):
        try:
            img = image_to_bgr(msg)
        except ValueError as e:
            self.get_logger().warn(str(e), throttle_duration_sec=5.0)
            return
        with self._lock:
            self._frame, self._frame_t = img, time.monotonic()
            self._frames += 1

    def _on_info(self, msg):
        if msg.k[0] > 0 and msg.width > 0:
            self.fx = float(msg.k[0])
            self.hfov = 2.0 * math.atan(msg.width / (2.0 * self.fx))

    def _on_scan(self, msg):
        with self._lock:
            self._scan = msg

    def _on_odom(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        with self._lock:
            self._pose = (p.x, p.y, yaw)

    # ---- sensors ---------------------------------------------------------
    def wait_until_ready(self, timeout=30.0) -> bool:
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            with self._lock:
                ok = self._frame is not None and self._scan is not None and self._pose is not None
            if ok:
                return True
            time.sleep(0.2)
        missing = [n for n, v in (('camera', self._frame), ('scan', self._scan), ('odom', self._pose)) if v is None]
        self.get_logger().error(f'sensors not ready: {missing}')
        return False

    def latest_frame(self):
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def wait_for_fresh_frame(self, timeout=3.0, settle=0.3):
        """Frame captured after the robot has stopped (avoids motion blur/stale views)."""
        t_req = time.monotonic() + settle
        time.sleep(settle)
        while time.monotonic() - t_req < timeout:
            with self._lock:
                if self._frame is not None and self._frame_t > t_req:
                    return self._frame.copy()
            time.sleep(0.02)
        return self.latest_frame()

    def focal_px(self, width):
        return self.fx if self.fx else (width / 2.0) / math.tan(self.hfov / 2.0)

    def pose(self):
        with self._lock:
            return self._pose

    def range_in_sector(self, bearing, half_width):
        """Minimum valid lidar range within [bearing-hw, bearing+hw] (robot frame, rad)."""
        with self._lock:
            s = self._scan
        if s is None:
            return math.inf
        r = np.asarray(s.ranges, dtype=float)
        ang = s.angle_min + np.arange(len(r)) * s.angle_increment
        diff = np.abs((ang - bearing + np.pi) % (2 * np.pi) - np.pi)
        sel = r[(diff <= half_width) & np.isfinite(r) & (r >= s.range_min) & (r <= s.range_max)]
        return float(sel.min()) if sel.size else math.inf

    def front_distance(self, half_width=math.radians(30)):
        return self.range_in_sector(0.0, half_width)

    # ---- motion + safety layer (Task 4, Qiu Yuxin) -----------------------
    def send_velocity(self, vx, wz):
        vx = max(-self.max_lin, min(self.max_lin, vx))
        wz = max(-self.max_ang, min(self.max_ang, wz))
        if vx > 0 and self.front_distance(self.emergency_half_width) < self.emergency_range:
            if self.safety_stops == 0 or vx > 0.01:
                self.get_logger().warn('safety stop: obstacle ahead', throttle_duration_sec=2.0)
            self.safety_stops += 1
            vx = 0.0
        if self.stamped:
            msg = TwistStamped()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = 'base_link'
            msg.twist.linear.x, msg.twist.angular.z = float(vx), float(wz)
        else:
            msg = Twist()
            msg.linear.x, msg.angular.z = float(vx), float(wz)
        self.cmd_pub.publish(msg)

    def stop(self):
        for _ in range(3):
            self.send_velocity(0.0, 0.0)
            time.sleep(0.05)

    def rotate_by(self, angle, cancel=None, tol=math.radians(2.0), max_w=0.6, min_w=0.12, timeout=30.0):
        """Closed-loop in-place rotation using odometry yaw. Returns final error (rad)."""
        start = self.pose()
        if start is None:
            return angle
        target = wrap(start[2] + angle)
        t0 = time.monotonic()
        err = angle
        while time.monotonic() - t0 < timeout:
            if cancel is not None and cancel.is_set():
                break
            err = wrap(target - self.pose()[2])
            if abs(err) < tol:
                break
            w = max(min_w, min(max_w, 1.5 * abs(err)))
            self.send_velocity(0.0, math.copysign(w, err))
            time.sleep(0.05)
        self.stop()
        time.sleep(0.2)
        return wrap(target - self.pose()[2])

    def drive_forward(self, distance, stop_range=None, cancel=None, speed=0.15,
                      sector=math.radians(12), timeout=60.0):
        """Drive straight (odometry heading hold). Returns (travelled, reason)."""
        p0 = self.pose()
        if p0 is None:
            return 0.0, 'no_odom'
        heading = p0[2]
        t0 = time.monotonic()
        reason = 'distance'
        travelled = 0.0
        while True:
            p = self.pose()
            travelled = math.hypot(p[0] - p0[0], p[1] - p0[1])
            if travelled >= distance:
                break
            if cancel is not None and cancel.is_set():
                reason = 'cancelled'
                break
            if time.monotonic() - t0 > timeout:
                reason = 'timeout'
                break
            front = self.front_distance(sector)
            if stop_range is not None and front <= stop_range:
                reason = 'range'
                break
            if self.front_distance(self.emergency_half_width) < self.emergency_range:
                reason = 'obstacle'
                break
            remaining = distance - travelled
            v = min(speed, max(0.05, 0.8 * remaining))
            if stop_range is not None and math.isfinite(front):
                v = min(v, max(0.05, 0.6 * (front - stop_range)))
            self.send_velocity(v, 2.0 * wrap(heading - p[2]))
            time.sleep(0.05)
        self.stop()
        return travelled, reason

    def shutdown(self):
        try:
            self.stop()
        finally:
            self._executor.shutdown()
            self.destroy_node()
