"""Language-directed object approach with search behaviour.

Contribution: Qiu Yuxin - Task 4.i / 4.ii.

Design: a VLM call takes 1-4 s, far too slow for a classic per-frame visual
servo.  Instead each VLM answer is turned into a *geometric* sub-goal that
fast local loops execute:

   SEARCH  -- target not visible: rotate +search_step (closed loop on odom),
              re-query; give up after a full turn.
   ALIGN   -- bearing of the box centre  b = atan((w/2 - u) / fx)
              -> closed-loop rotate_by(b) so the box centre moves to the
              image centre.
   MEASURE -- lidar range in the angular sector spanned by the box gives the
              object distance (fallback: ground-plane estimate from the box
              bottom edge for floor objects).
   ADVANCE -- drive straight (heading hold) by min(max_step, range - stop)
              while the lidar keeps watching the front sector, then re-query.
   STOP    -- when range <= stop_range, or the box fills the image, or the
              target left the image over its top/bottom edge (the camera is
              10 cm above the floor and cannot see objects on a table from
              close by).  Objects on a table are above the lidar plane, so
              while the lidar cannot confirm the distance the robot advances
              in small steps (final_creep) and keeps looking.

Obstacles: if something beside the path (not the target) stops the robot, it
turns away from that side, drives a short detour and looks again (bounded).

Safety: every forward command also passes the emergency clamp in
RobotInterface.send_velocity (front sector < emergency_stop_range -> vx = 0),
the loop is bounded in iterations and time, and it is cancellable.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

from .grounding import VLMGrounder


@dataclass
class ApproachResult:
    success: bool
    reason: str
    final_range: float = math.inf
    queries: int = 0
    searched_deg: float = 0.0
    duration_s: float = 0.0
    initially_visible: bool | None = None
    trace: list = field(default_factory=list)


class ApproachController:
    def __init__(self, robot, grounder: VLMGrounder, cfg: dict | None = None, log=print):
        c = cfg or {}
        self.robot = robot
        self.grounder = grounder
        self.log = log
        self.stop_range = float(c.get('stop_range', 0.40))
        self.search_step = math.radians(float(c.get('search_step_deg', 45)))
        self.align_tol = math.radians(float(c.get('align_tolerance_deg', 4)))
        self.max_step = float(c.get('max_step', 0.7))
        self.speed = float(c.get('speed', 0.15))
        self.close_box_h = float(c.get('close_box_height', 0.6))
        self.near_range = float(c.get('near_range', 1.1))
        self.min_sector = math.radians(float(c.get('min_sector_deg', 3)))
        self.max_iter = int(c.get('max_iterations', 30))
        self.timeout = float(c.get('timeout_s', 240))
        self.cam_h = float(c.get('camera_height', 0.1))
        self.lost_retries = int(c.get('lost_retries', 1))
        self.final_creep = float(c.get('final_creep', 0.3))
        self.min_step = float(c.get('min_step', 0.08))
        # half-angle covering the robot body (+margin) at stop_range, e.g. atan(0.21/0.40) = 28 deg
        self.max_detours = int(c.get('max_detours', 2))
        self.detour_angle = math.radians(float(c.get('detour_angle_deg', 35)))
        self.detour_step = float(c.get('detour_step', 0.3))
        self.body_sector = math.atan((float(c.get('robot_half_width', 0.16)) + 0.05) / self.stop_range)

    def _bearing_and_sector(self, bbox, w):
        fx = self.robot.focal_px(w)
        x1, _, x2, _ = bbox
        u = (x1 + x2) / 2
        bearing = math.atan((w / 2 - u) / fx)
        a1, a2 = math.atan((w / 2 - x1) / fx), math.atan((w / 2 - x2) / fx)
        half = max(self.min_sector, abs(a1 - a2) / 2)
        return bearing, half

    def _exit_distance(self, bbox, w, h, rng):
        """Distance at which the box's top edge would leave the image (0 if below the horizon)."""
        f = self.robot.focal_px(w)
        up = (h / 2 - bbox[1]) / f          # tan(elevation of the top edge)
        return 0.0 if up <= 0 else rng * up / ((h / 2) / f)

    def _ground_plane_range(self, bbox, w, h):
        fy = self.robot.focal_px(w)
        below = (bbox[3] - h / 2) / fy
        return self.cam_h / math.tan(below) if below > 0.02 else math.inf

    def run(self, target: str, cancel=None) -> ApproachResult:
        t0 = time.monotonic()
        res = ApproachResult(False, 'unknown')
        searched = 0.0
        last = None
        lost = 0
        detours = 0
        for _ in range(self.max_iter):
            if cancel is not None and cancel.is_set():
                res.reason = 'cancelled'
                break
            if time.monotonic() - t0 > self.timeout:
                res.reason = 'timeout'
                break
            frame = self.robot.wait_for_fresh_frame()
            if frame is None:
                res.reason = 'no camera image'
                break
            h, w = frame.shape[:2]
            det = self.grounder.locate(frame, target)
            res.queries += 1
            if res.initially_visible is None:
                res.initially_visible = det.found
            if not det.found:
                if last is not None and last['near']:
                    # The target left the low camera's view over the top/bottom edge
                    # because we are already close: creep the last bit on lidar.
                    lid = last['lidar']
                    creep = min(lid - self.stop_range, self.max_step) if lid < 2.0 else self.final_creep
                    if creep > 0.03:
                        self.robot.drive_forward(creep, stop_range=self.stop_range, cancel=cancel, speed=0.08)
                    res.success, res.reason = True, 'close (target left the camera view)'
                    break
                if last is not None and lost < self.lost_retries:
                    lost += 1
                    self.log('[approach] target lost, re-checking')
                    continue
                if searched >= 2 * math.pi - 1e-3:
                    res.reason = 'not found after a full turn'
                    break
                self.log(f'[approach] {target} not visible - searching ({math.degrees(searched):.0f} deg so far)')
                self.robot.rotate_by(self.search_step, cancel=cancel)
                searched += self.search_step
                last, lost = None, 0
                continue

            lost = 0
            bearing, half = self._bearing_and_sector(det.bbox, w)
            lidar = self.robot.range_in_sector(bearing, half)
            rng = lidar if math.isfinite(lidar) else self._ground_plane_range(det.bbox, w, h)
            box_h = (det.bbox[3] - det.bbox[1]) / h
            top = det.bbox[1] <= 0.03 * h           # object rises above the view (close or tall)
            bottom = det.bbox[3] >= 0.97 * h        # floor object below the view (close)
            # Objects on a table are above the lidar plane, so the lidar may see
            # past them; then only the image tells us that we are close.
            lidar_confirms = lidar < self.near_range
            last = {'lidar': lidar, 'near': top or (bottom and rng < self.near_range)}
            res.trace.append({'bbox': [round(v) for v in det.bbox], 'bearing_deg': round(math.degrees(bearing), 1),
                              'range': None if not math.isfinite(rng) else round(rng, 2),
                              'box_h': round(box_h, 2)})
            self.log(f'[approach] {det.label}: bearing {math.degrees(bearing):+.1f} deg, '
                     f'range {rng:.2f} m, box height {box_h:.2f}')
            if rng <= self.stop_range + 0.05 or (box_h >= self.close_box_h and not lidar_confirms):
                res.success, res.reason = True, 'reached'
                break
            if abs(bearing) > self.align_tol:
                self.robot.rotate_by(bearing, cancel=cancel)
                if abs(bearing) > math.radians(20):
                    continue          # large turn: look again before driving
                ahead = self.robot.range_in_sector(0.0, half)
                if math.isfinite(ahead):
                    rng = ahead
            step = min(self.max_step, rng - self.stop_range) if math.isfinite(rng) else self.max_step / 2
            if top and not lidar_confirms:
                step = min(step, self.final_creep)  # elevated target: small steps, keep looking
            elif not top and math.isfinite(rng):
                # do not drive so far that the object's top edge leaves the view
                step = min(step, max(self.min_step, rng - 1.1 * self._exit_distance(det.bbox, w, h, rng)))
            if step <= 0.02:
                res.success, res.reason = True, 'reached'
                break
            # watch the whole target AND the robot's own width at the stopping distance
            sector = max(half, self.body_sector)
            travelled, why = self.robot.drive_forward(step, stop_range=self.stop_range, cancel=cancel,
                                                      speed=self.speed, sector=sector)
            if why in ('range', 'obstacle'):
                if self.robot.range_in_sector(0.0, half) <= self.stop_range + 0.15:
                    res.success, res.reason = True, 'reached'
                    break
                # stopped by something beside the path, not by the target
                if detours >= self.max_detours:
                    res.reason = 'blocked by an obstacle'
                    break
                detours += 1
                left = self.robot.range_in_sector(sector / 2, sector / 2)
                right = self.robot.range_in_sector(-sector / 2, sector / 2)
                turn = -self.detour_angle if left < right else self.detour_angle
                self.log(f'[approach] obstacle on the {"left" if left < right else "right"} - detour {detours}')
                self.robot.rotate_by(turn, cancel=cancel)
                self.robot.drive_forward(self.detour_step, stop_range=self.stop_range, cancel=cancel,
                                         speed=self.speed, sector=self.body_sector)
        else:
            res.reason = 'too many iterations'
        self.robot.stop()
        res.final_range = self.robot.front_distance(math.radians(15))
        res.searched_deg = math.degrees(searched)
        res.duration_s = time.monotonic() - t0
        return res


def approach_reply(obj: str, r: ApproachResult) -> str:
    if r.success:
        d = f' (about {r.final_range:.1f} m in front of me)' if math.isfinite(r.final_range) else ''
        return f'I am now next to the {obj}{d}. Anything else?'
    if r.reason == 'not found after a full turn':
        return f'Sorry, I looked all around but I could not find the {obj} here.'
    if r.reason == 'cancelled':
        return f'OK, I stopped moving towards the {obj}.'
    if r.reason == 'blocked by an obstacle':
        return f'I stopped because something is in the way before the {obj}.'
    return f'Sorry, I could not get to the {obj} ({r.reason}).'
