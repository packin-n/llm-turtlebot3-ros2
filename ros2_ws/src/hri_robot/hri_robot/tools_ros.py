"""Small command-line tools.

Contribution: Chen ZiHan and Qiu Yuxin (joint).
  ros2 run hri_robot record_pose     print AMCL pose (map + world frame) -> rooms.yaml
  ros2 run hri_robot capture_frame   save the current camera frame (Task 1 evidence)
      [--ground "blue mug" --profile qwen_flash]  also draw the VLM box on it
  ros2 run hri_robot check_models    verify API keys / model access (text + image)
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time


def _args(ap):
    return ap.parse_args([a for a in sys.argv[1:] if not a.startswith('--ros-args')])


def record_pose_main():
    import rclpy
    from geometry_msgs.msg import PoseWithCovarianceStamped
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile

    from .config import load_configs
    from .gz_tools import model_pose
    from .navigator import map_to_world
    origin = tuple(load_configs()['rooms'].get('map_origin_in_world', (0, 0, 0)))
    rclpy.init()
    node = Node('record_pose')
    got = {}

    def cb(msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        got['pose'] = (p.x, p.y, math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2)))

    qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    node.create_subscription(PoseWithCovarianceStamped, '/amcl_pose', cb, qos)
    t0 = time.time()
    while 'pose' not in got and time.time() - t0 < 10:
        rclpy.spin_once(node, timeout_sec=0.2)
    if 'pose' in got:
        mx, my, myaw = got['pose']
        wx, wy, wyaw = map_to_world(mx, my, myaw, origin)
        print(f'AMCL (map frame):   x: {mx:.2f}, y: {my:.2f}, yaw: {myaw:.3f}')
        print(f'rooms.yaml (world): {{x: {wx:.2f}, y: {wy:.2f}, yaw: {wyaw:.3f}}}')
    else:
        print('no /amcl_pose received (is Nav2 running and localised?)')
    gt = model_pose()
    if gt:
        print(f'Gazebo ground truth: x: {gt[0]:.2f}, y: {gt[1]:.2f}, yaw: {gt[2]:.3f}')
    node.destroy_node()
    rclpy.try_shutdown()


def capture_frame_main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='frames')
    ap.add_argument('--ground', default=None, help='object to locate with the VLM, e.g. "blue mug"')
    ap.add_argument('--profile', default='qwen_flash')
    args = _args(ap)
    import cv2
    import rclpy

    from .config import load_configs
    from .robot_interface import RobotInterface
    cfgs = load_configs()
    rclpy.init()
    robot = RobotInterface(cfgs['robot'])
    if not robot.wait_until_ready(20):
        print('camera not ready')
    img = robot.wait_for_fresh_frame()
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, time.strftime('frame_%Y%m%d_%H%M%S.png'))
    if img is not None:
        cv2.imwrite(path, img)
        print(f'saved {path}  ({img.shape[1]}x{img.shape[0]}, hfov {math.degrees(robot.hfov):.1f} deg)')
        if args.ground:
            from .grounding import VLMGrounder
            from .llm_client import CallLogger, make_client
            prof = cfgs['models']['profiles'][args.profile]
            g = VLMGrounder(make_client(prof['grounder'], CallLogger(None)), prof.get('grounding_style', 'generic'),
                            debug_dir=args.out)
            d = g.locate(img, args.ground)
            print(f'{args.ground}: found={d.found} bbox={d.bbox} label={d.label} ({d.latency_s:.2f} s) raw={d.raw!r}')
    robot.shutdown()
    rclpy.try_shutdown()


def check_models_main():
    ap = argparse.ArgumentParser()
    ap.add_argument('profiles', nargs='*', default=['qwen_flash', 'gemma4'])
    args = _args(ap)
    import numpy as np

    from .config import load_configs
    from .llm_client import CallLogger, make_client
    cfgs = load_configs()
    img = np.full((240, 320, 3), 255, np.uint8)
    img[60:180, 110:210] = (0, 0, 220)          # a red square (BGR)
    for p in args.profiles:
        prof = cfgs['models']['profiles'][p]
        for role in ('parser', 'vlm'):
            try:
                c = make_client(prof[role], CallLogger(None), cfgs['models'].get('pricing'))
                if role == 'parser':
                    r = c.complete([{'role': 'user', 'content': 'Reply with the JSON {"ok": true}.'}],
                                   json_mode=True, max_tokens=50)
                else:
                    r = c.complete([{'role': 'user', 'content': 'What colour is the square? One word.'}],
                                   images=[('image:', img)], max_tokens=50)
                print(f'[OK]   {p:12s} {role:7s} {c.model:24s} {r.latency_s:5.2f} s  -> {r.text.strip()[:40]!r}')
            except Exception as e:  # noqa: BLE001
                print(f'[FAIL] {p:12s} {role:7s} {e}')
