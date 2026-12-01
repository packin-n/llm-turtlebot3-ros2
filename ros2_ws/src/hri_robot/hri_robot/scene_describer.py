"""VLM scene description and visual question answering.

Contribution: Chen ZiHan and Qiu Yuxin (joint) - Task 3.i / 3.ii (used by the Task 5 integration and
the "no room numbers" bonus mode).

* describe(): captures one front frame, or rotates in place (closed loop on
  odometry) to capture N labelled views covering 360 deg, then asks the VLM
  for a short first-person report.  The robot returns to its initial heading.
* answer(): follow-up VQA ("is there anything on the floor?").  It re-uses
  the views captured at the current position while the robot has not moved,
  so the answer refers to the same scene the user was just told about.
* room_matches(): yes/no check used by find_room.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field

from .llm_client import BaseClient, extract_json

DESCRIBE_SYSTEM = """You are the eyes of a small indoor robot. Its camera is only 10 cm above the floor, so furniture looks tall and table tops are seen from below.
You receive one or more camera images, each labelled with the direction it was taken in.
Write the robot's spoken report to its user:
- first person, 1 to 3 short sentences, starting with "I can see";
- name the main furniture and EVERY small everyday object (cups, balls, boxes, bins, cones, plants, bottles ...) with its colour and a simple spatial relation (on the table, on the floor next to the chair, behind me, to my left);
- only mention things that are clearly visible - never guess; if something is uncertain, say "what looks like";
- do not describe walls, floor texture, lighting or the images themselves;
- views may overlap: do not count the same object twice."""

VQA_SYSTEM = """You are the eyes of a small indoor robot (camera 10 cm above the floor).
Answer the user's question about the attached camera images in one or two short, first-person sentences.
Base the answer only on what is clearly visible. When counting, avoid double-counting objects that appear in two overlapping views.
If the images do not show enough to answer, say so and suggest looking around."""

MATCH_SYSTEM = """You check whether a room seen by a robot matches a description.
Reply ONLY with JSON: {"match": true|false, "evidence": "<short reason>"}."""


@dataclass
class ViewSet:
    views: list = field(default_factory=list)    # [(label, image)]
    pose: tuple | None = None
    look_around: bool = False
    t: float = 0.0


@dataclass
class DescribeResult:
    text: str
    n_views: int
    latency_s: float
    vlm_latency_s: float
    ok: bool = True


def _direction_label(deg):
    d = int(round(deg)) % 360
    names = {0: 'straight ahead', 90: 'to my left', 180: 'behind me', 270: 'to my right'}
    return names.get(d, f'turned {d} deg to the left' if d <= 180 else f'turned {360 - d} deg to the right')


class SceneDescriber:
    def __init__(self, robot, client: BaseClient, cfg: dict | None = None, debug_dir: str | None = 'logs/frames',
                 log=print):
        cfg = cfg or {}
        self.robot = robot
        self.client = client
        self.scan_angles = [float(a) for a in cfg.get('scan_angles_deg', [0, 60, 120, 180, 240, 300])]
        self.max_tokens = int(cfg.get('max_tokens', 400))
        self.move_tol = float(cfg.get('cache_move_tolerance_m', 0.25))
        self.yaw_tol = math.radians(float(cfg.get('cache_yaw_tolerance_deg', 15)))
        self.debug_dir = debug_dir
        self.log = log
        self.cache = ViewSet()
        self.room_memory: dict[int, str] = {}

    # ---- capture -------------------------------------------------------
    def capture(self, look_around: bool, cancel=None) -> ViewSet:
        views = []
        start = self.robot.pose()
        if not look_around:
            img = self.robot.wait_for_fresh_frame()
            if img is not None:
                views.append(('Image 1 (straight ahead):', img))
        else:
            current = 0.0
            for i, a in enumerate(self.scan_angles):
                if cancel is not None and cancel.is_set():
                    break
                delta = math.radians(a) - current
                if abs(delta) > 1e-3:
                    self.robot.rotate_by(math.atan2(math.sin(delta), math.cos(delta)), cancel=cancel)
                    current = math.radians(a)
                img = self.robot.wait_for_fresh_frame()
                if img is not None:
                    views.append((f'Image {i + 1} ({_direction_label(a)}):', img))
            if abs(current) > 1e-3 and start is not None:   # face the original heading again
                now = self.robot.pose()
                back = math.atan2(math.sin(start[2] - now[2]), math.cos(start[2] - now[2]))
                self.robot.rotate_by(back, cancel=cancel)
        self._save(views)
        self.cache = ViewSet(views, self.robot.pose(), look_around, time.time())
        return self.cache

    def _save(self, views):
        if not self.debug_dir or not views:
            return
        try:
            import cv2
            os.makedirs(self.debug_dir, exist_ok=True)
            stamp = time.strftime('%H%M%S')
            for i, (_, img) in enumerate(views):
                cv2.imwrite(os.path.join(self.debug_dir, f'view_{stamp}_{i + 1}.jpg'), img)
        except Exception:  # noqa: BLE001 - debug output only
            pass

    def cache_valid(self) -> bool:
        if not self.cache.views or self.cache.pose is None:
            return False
        p = self.robot.pose()
        if p is None:
            return False
        moved = math.hypot(p[0] - self.cache.pose[0], p[1] - self.cache.pose[1])
        turned = abs(math.atan2(math.sin(p[2] - self.cache.pose[2]), math.cos(p[2] - self.cache.pose[2])))
        return moved < self.move_tol and (self.cache.look_around or turned < self.yaw_tol)

    # ---- VLM calls -----------------------------------------------------
    def describe(self, look_around=False, room: int | None = None, room_name: str | None = None,
                 cancel=None) -> DescribeResult:
        t0 = time.perf_counter()
        vs = self.capture(look_around, cancel)
        if not vs.views:
            return DescribeResult('Sorry, I cannot get an image from my camera right now.', 0,
                                  time.perf_counter() - t0, 0.0, ok=False)
        where = f'The robot has just arrived in Room {room} ({room_name}). ' if room else ''
        scope = 'These images cover a full turn on the spot. ' if look_around else ''
        prompt = f'{where}{scope}Describe what you can see.'
        try:
            r = self.client.complete([{'role': 'system', 'content': DESCRIBE_SYSTEM},
                                      {'role': 'user', 'content': prompt}],
                                     images=vs.views, max_tokens=self.max_tokens, stage='describe')
        except Exception as e:  # noqa: BLE001
            self.log(f'[describe] VLM error: {e}')
            return DescribeResult('Sorry, my vision service is not responding right now.', len(vs.views),
                                  time.perf_counter() - t0, 0.0, ok=False)
        text = r.text.strip() or 'I cannot make out anything clearly.'
        if room is not None:
            self.room_memory[room] = text
        return DescribeResult(text, len(vs.views), time.perf_counter() - t0, r.latency_s)

    def answer(self, question: str, look_around=False, cancel=None) -> DescribeResult:
        t0 = time.perf_counter()
        vs = self.cache if (self.cache_valid() and (self.cache.look_around or not look_around)) \
            else self.capture(look_around, cancel)
        if not vs.views:
            return DescribeResult('Sorry, I cannot get an image from my camera right now.', 0,
                                  time.perf_counter() - t0, 0.0, ok=False)
        try:
            r = self.client.complete([{'role': 'system', 'content': VQA_SYSTEM},
                                      {'role': 'user', 'content': f'Question: {question}'}],
                                     images=vs.views, max_tokens=self.max_tokens, stage='vqa')
        except Exception as e:  # noqa: BLE001
            self.log(f'[vqa] VLM error: {e}')
            return DescribeResult('Sorry, my vision service is not responding right now.', len(vs.views),
                                  time.perf_counter() - t0, 0.0, ok=False)
        return DescribeResult(r.text.strip(), len(vs.views), time.perf_counter() - t0, r.latency_s)

    def room_matches(self, description: str, cancel=None) -> tuple[bool, str]:
        vs = self.capture(True, cancel)
        if not vs.views:
            return False, 'no camera image'
        try:
            r = self.client.complete([{'role': 'system', 'content': MATCH_SYSTEM},
                                      {'role': 'user', 'content': f'Does this room contain {description}?'}],
                                     images=vs.views, json_mode=True, max_tokens=200, stage='find_room')
            d = extract_json(r.text)
            return bool(d.get('match')), str(d.get('evidence', ''))
        except Exception as e:  # noqa: BLE001
            return False, f'vision error: {e}'
