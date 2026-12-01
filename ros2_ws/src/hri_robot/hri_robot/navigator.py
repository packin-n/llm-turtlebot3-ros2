"""Room navigation: room number -> waypoint -> Nav2 goal -> natural-language result.

Contribution: Chen ZiHan - Task 2.ii.

Waypoints are stored in config/rooms.yaml in the *world* frame together with
the map origin (the pose at which SLAM was started, i.e. where the map frame
lies in the world).  They are converted to the map frame here, so that the
same file serves navigation (map frame) and ground-truth evaluation (world
frame).  Uses the Nav2 Simple Commander API (BasicNavigator).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass


def world_to_map(x, y, yaw, origin):
    """origin = (x0, y0, yaw0): pose of the map frame expressed in the world."""
    x0, y0, a0 = origin
    dx, dy = x - x0, y - y0
    c, s = math.cos(-a0), math.sin(-a0)
    return c * dx - s * dy, s * dx + c * dy, math.atan2(math.sin(yaw - a0), math.cos(yaw - a0))


def map_to_world(x, y, yaw, origin):
    x0, y0, a0 = origin
    c, s = math.cos(a0), math.sin(a0)
    return x0 + c * x - s * y, y0 + s * x + c * y, math.atan2(math.sin(yaw + a0), math.cos(yaw + a0))


@dataclass
class NavOutcome:
    room: int
    status: str             # SUCCEEDED / FAILED / CANCELED / TIMEOUT
    duration_s: float
    attempts: int = 1
    detail: str = ''

    @property
    def ok(self):
        return self.status == 'SUCCEEDED'


def describe_outcome(o: NavOutcome, room_name: str) -> str:
    if o.ok:
        return f'I have arrived in Room {o.room} ({room_name}).'
    if o.status == 'CANCELED':
        return f'I stopped before reaching Room {o.room}, as requested.'
    if o.status == 'TIMEOUT':
        return f'Sorry, it took too long to reach Room {o.room}, so I stopped.'
    return f'Sorry, I could not reach Room {o.room} ({room_name}); the path seems to be blocked.'


class RoomNavigator:
    def __init__(self, rooms_cfg: dict, timeout_s: float = 180.0, retries: int = 1, log=print):
        from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult
        self.TaskResult = TaskResult
        self.nav = BasicNavigator()
        self.rooms = rooms_cfg['rooms']
        self.origin = tuple(rooms_cfg.get('map_origin_in_world', (0.0, 0.0, 0.0)))
        self.initial = rooms_cfg.get('initial_pose_world')
        self.timeout_s = timeout_s
        self.retries = retries
        self.log = log

    def make_pose(self, x, y, yaw):
        from geometry_msgs.msg import PoseStamped
        p = PoseStamped()
        p.header.frame_id = 'map'
        p.header.stamp = self.nav.get_clock().now().to_msg()
        p.pose.position.x, p.pose.position.y = float(x), float(y)
        p.pose.orientation.z = math.sin(yaw / 2)
        p.pose.orientation.w = math.cos(yaw / 2)
        return p

    def start(self, set_initial_pose=True):
        if set_initial_pose and self.initial is not None:
            mx, my, myaw = world_to_map(*self.initial, self.origin)
            self.nav.setInitialPose(self.make_pose(mx, my, myaw))
        self.log('[nav] waiting for Nav2 to become active ...')
        self.nav.waitUntilNav2Active()
        self.log('[nav] Nav2 is active')

    def goal_for(self, room: int):
        r = self.rooms[room]
        return world_to_map(r['x'], r['y'], r['yaw'], self.origin)

    def goto_room(self, room: int, cancel=None) -> NavOutcome:
        t0 = time.monotonic()
        status, attempts, detail = 'FAILED', 0, ''
        for attempt in range(self.retries + 1):
            attempts = attempt + 1
            if attempt > 0:
                self.log(f'[nav] retrying Room {room} after clearing costmaps')
                self.nav.clearAllCostmaps()
                time.sleep(1.0)
            gx, gy, gyaw = self.goal_for(room)
            self.log(f'[nav] goal Room {room}: map ({gx:.2f}, {gy:.2f}, {math.degrees(gyaw):.0f} deg)')
            if not self.nav.goToPose(self.make_pose(gx, gy, gyaw)):
                detail = 'goal rejected'
                continue
            last_print = 0.0
            while not self.nav.isTaskComplete():
                if cancel is not None and cancel.is_set():
                    self.nav.cancelTask()
                    return NavOutcome(room, 'CANCELED', time.monotonic() - t0, attempts)
                if time.monotonic() - t0 > self.timeout_s:
                    self.nav.cancelTask()
                    return NavOutcome(room, 'TIMEOUT', time.monotonic() - t0, attempts)
                fb = self.nav.getFeedback()
                if fb and time.monotonic() - last_print > 3.0:
                    last_print = time.monotonic()
                    self.log(f'[nav] distance remaining {fb.distance_remaining:.2f} m')
                time.sleep(0.1)
            result = self.nav.getResult()
            status = {self.TaskResult.SUCCEEDED: 'SUCCEEDED', self.TaskResult.CANCELED: 'CANCELED'}.get(
                result, 'FAILED')
            if status != 'FAILED':
                break
        return NavOutcome(room, status, time.monotonic() - t0, attempts, detail)

    def cancel(self):
        try:
            self.nav.cancelTask()
        except Exception:  # noqa: BLE001
            pass

    def shutdown(self):
        self.nav.destroy_node()
