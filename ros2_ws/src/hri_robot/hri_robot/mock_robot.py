"""Offline 2-D stand-in for the simulated robot + a rule-based fake VLM/LLM.

Contribution: Qiu Yuxin - testing infrastructure for the Task 4 controllers.

MockRobot implements the RobotInterface API on top of world_layout (lidar by
ray casting, odometry = world pose, blank camera frames).  The fake model
answers grounding / description queries from ground-truth geometry.  This is
only used for unit tests and `--mock` dry runs of the dialogue logic; it is
NOT used for any reported result.
"""
from __future__ import annotations

import json
import math
import random
import re

import numpy as np

from . import world_layout as W


class MockRobot:
    def __init__(self, x=W.SPAWN[0], y=W.SPAWN[1], yaw=W.SPAWN[2], hfov=1.085595, img=(480, 640),
                 noise=0.0, seed=0):
        self.x, self.y, self.yaw = x, y, yaw
        self.hfov = hfov
        self.img = img
        self.noise = noise
        self.rng = random.Random(seed)
        self.obstacles = W.lidar_obstacles()
        self.emergency_range = 0.30
        self.collided = False
        self.log = []

    # sensors
    def wait_until_ready(self, timeout=0):
        return True

    def wait_for_fresh_frame(self, timeout=0, settle=0):
        return np.zeros((*self.img, 3), dtype=np.uint8)

    latest_frame = wait_for_fresh_frame

    def focal_px(self, width):
        return (width / 2.0) / math.tan(self.hfov / 2.0)

    def pose(self):
        return (self.x, self.y, self.yaw)

    def true_pose(self):
        return self.pose()

    def range_in_sector(self, bearing, half_width):
        n = max(1, int(math.degrees(2 * half_width)))
        best = math.inf
        for i in range(n + 1):
            a = self.yaw + bearing - half_width + i * (2 * half_width / n)
            best = min(best, W.raycast(self.x, self.y, a, 3.5, self.obstacles))
        return best

    def front_distance(self, half_width=math.radians(30)):
        return self.range_in_sector(0.0, half_width)

    # motion
    def send_velocity(self, vx, wz):
        pass

    def stop(self):
        pass

    def rotate_by(self, angle, cancel=None, **_):
        err = self.rng.gauss(0, self.noise * 0.05) if self.noise else 0.0
        self.yaw = W.wrap(self.yaw + angle + err)
        self.log.append(('rotate', round(math.degrees(angle), 1)))
        return -err

    def drive_forward(self, distance, stop_range=None, cancel=None, speed=0.15, sector=math.radians(12), **_):
        travelled, reason = 0.0, 'distance'
        while travelled < distance:
            if stop_range is not None and self.front_distance(sector) <= stop_range:
                reason = 'range'
                break
            if self.front_distance(math.radians(30)) < self.emergency_range:
                reason = 'obstacle'
                break
            step = min(0.02, distance - travelled)
            self.x += step * math.cos(self.yaw)
            self.y += step * math.sin(self.yaw)
            travelled += step
            if self.range_in_sector(0.0, math.pi) < 0.12:
                self.collided = True
        self.log.append(('drive', round(travelled, 2), reason))
        return travelled, reason

    def teleport(self, x, y, yaw):
        self.x, self.y, self.yaw = x, y, yaw


class MockNavigator:
    def __init__(self, robot: MockRobot, rooms_cfg: dict):
        self.robot = robot
        self.rooms = rooms_cfg['rooms']

    def start(self, set_initial_pose=True):
        pass

    def goto_room(self, room, cancel=None):
        from .navigator import NavOutcome
        r = self.rooms[room]
        self.robot.teleport(r['x'], r['y'], r['yaw'])
        return NavOutcome(room, 'SUCCEEDED', 0.0)

    def cancel(self):
        pass

    def shutdown(self):
        pass


_NUM = {'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5,
        'first': 1, 'second': 2, 'third': 3, 'fourth': 4, 'fifth': 5}


def rule_parse(utterance: str, room_names: dict) -> dict:
    """Tiny keyword parser - ONLY for offline tests (the real system uses the LLM)."""
    u = utterance.lower()
    if re.search(r'\b(stop|halt|freeze)\b', u):
        return {'action': 'stop'}
    m = re.search(r'room\s+(\d+|one|two|three|four|five)|(first|second|third|fourth|fifth)\s+room', u)
    if m:
        tok = m.group(1) or m.group(2)
        n = int(tok) if tok.isdigit() else _NUM[tok]
        return {'action': 'goto_room', 'room': n,
                'describe_on_arrival': bool(re.search(r'look|see|check', u))}
    for n, name in room_names.items():
        if name in u and re.search(r'\b(go|head|drive)\b', u):
            return {'action': 'goto_room', 'room': n, 'describe_on_arrival': False}
    m = re.search(r'(?:move|go|drive|get)\s+(?:to|towards|near)\s+(?:the\s+)?(.+)', u)
    if m:
        return {'action': 'approach', 'object': m.group(1).strip(' ?.!')}
    m = re.search(r'room with (?:a |the )?(.+)', u)
    if m:
        return {'action': 'find_room', 'description': m.group(1)}
    if '?' in u or 'see' in u:
        return {'action': 'describe', 'question': None if 'what can you see' in u else utterance,
                'look_around': 'around' in u}
    return {'action': 'chat', 'reply': 'I can go to a room, describe what I see or move to an object.'}


def make_mock_responder(robot: MockRobot, room_names: dict):
    def responder(messages, images, stage):
        text = messages[-1]['content']
        if stage == 'parse':
            utt = text.rsplit('User:', 1)[-1].strip()
            return json.dumps(rule_parse(utt, room_names))
        if stage == 'ground':
            m = re.search(r'(?:Find|Detect|Locate) the (.+?) in (?:this|the)', text)
            t = W.find_thing(m.group(1)) if m else None
            h, w = robot.img
            if t is None or t.name not in [v[0].name for v in W.visible_things(*robot.pose(), robot.hfov)]:
                return '{"found": false}'
            box = W.project_bbox(t, *robot.pose(), w, h, robot.hfov)
            if box is None:
                return '{"found": false}'
            nb = [round(box[0] / w * 1000), round(box[1] / h * 1000), round(box[2] / w * 1000),
                  round(box[3] / h * 1000)]
            return json.dumps({'found': True, 'bbox': nb, 'label': t.label})
        room = W.room_of(robot.x, robot.y)
        if len(images) > 1:
            things = [t for t in W.THINGS if t.room == room]
        else:
            things = [v[0] for v in W.visible_things(*robot.pose(), robot.hfov)]
        if stage == 'find_room':
            want = text.lower()
            ok = any(any(s in want for s in t.synonyms) for t in things)
            return json.dumps({'match': ok, 'evidence': ', '.join(t.label for t in things)})
        if not things:
            return 'I can see only walls.'
        return 'I can see ' + ', '.join(f'a {t.label}' for t in things) + '.'
    return responder
