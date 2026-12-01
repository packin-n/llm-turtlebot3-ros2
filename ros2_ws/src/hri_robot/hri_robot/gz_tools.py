"""Gazebo Harmonic helpers for evaluation: ground-truth robot pose and teleport.

Contribution: Chen ZiHan and Qiu Yuxin (joint) - Task 3.iii / 4.iii / 5.ii evaluation.
Uses the `gz` command-line tool, so it needs no extra ROS bridge.  Ground
truth is used ONLY for logging and scoring - never by the controllers.
"""
from __future__ import annotations

import math
import re
import subprocess

_TRIPLE = re.compile(r'\[\s*(-?[\d.eE+-]+)\s+(-?[\d.eE+-]+)\s+(-?[\d.eE+-]+)\s*\]')


def model_pose(name='waffle_pi', world='default', timeout=10.0):
    """(x, y, yaw) of a model in the world frame, or None."""
    # `gz model` (Gazebo Harmonic) has no world option - it prints its help text for -w - and
    # always queries the running world, so `world` is not passed on
    try:
        out = subprocess.run(['gz', 'model', '-m', name, '-p'], capture_output=True, text=True,
                             timeout=timeout).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    tail = out.split('Pose', 1)[-1]
    trip = _TRIPLE.findall(tail)
    if len(trip) < 2:
        return None
    x, y, _ = (float(v) for v in trip[0])
    _, _, yaw = (float(v) for v in trip[1])
    return x, y, yaw


def set_model_pose(x, y, yaw, name='waffle_pi', world='default', z=0.01, timeout=10.0) -> bool:
    req = (f'name: "{name}", position: {{x: {x}, y: {y}, z: {z}}}, '
           f'orientation: {{x: 0, y: 0, z: {math.sin(yaw / 2)}, w: {math.cos(yaw / 2)}}}')
    try:
        r = subprocess.run(['gz', 'service', '-s', f'/world/{world}/set_pose', '--reqtype', 'gz.msgs.Pose',
                            '--reptype', 'gz.msgs.Boolean', '--timeout', '5000', '--req', req],
                           capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return 'true' in r.stdout.lower()
