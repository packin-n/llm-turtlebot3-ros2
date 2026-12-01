#!/usr/bin/env python3
"""Task 3.iii - capture the evaluation scenes from the simulated camera (Chen ZiHan and Qiu Yuxin).

Needs the simulation (five_rooms.launch.py) but NOT Nav2 (teleporting the
robot would confuse AMCL).  For every scene in scenes.yaml the robot is
teleported with `gz service`, the camera frame is saved to
eval/scenes/<id>.png and the geometric ground truth to eval/scenes/<id>.json.

    python3 eval/capture_scenes.py
"""
import json
import math
import os
import time

import cv2
import rclpy
import yaml

from common import EVAL_DIR
from hri_robot import world_layout as W
from hri_robot.config import load_configs
from hri_robot.gz_tools import model_pose, set_model_pose
from hri_robot.robot_interface import RobotInterface


def main():
    out = os.path.join(EVAL_DIR, 'scenes')
    os.makedirs(out, exist_ok=True)
    scenes = yaml.safe_load(open(os.path.join(EVAL_DIR, 'scenes.yaml'), encoding='utf-8'))['scenes']
    rclpy.init()
    robot = RobotInterface(load_configs()['robot'])
    if not robot.wait_until_ready(30):
        raise SystemExit('camera/scan/odom not available - is the simulation running?')
    for s in scenes:
        x, y, yaw = s['pose']
        robot.stop()
        if not set_model_pose(x, y, yaw):
            print(f"{s['id']}: teleport failed (is `gz` on PATH and the world called 'default'?)")
            continue
        time.sleep(1.5)
        gt = model_pose() or (x, y, yaw)
        img = robot.wait_for_fresh_frame(timeout=5.0, settle=0.5)
        if img is None:
            print(f"{s['id']}: no image")
            continue
        cv2.imwrite(os.path.join(out, f"{s['id']}.png"), img)
        vis = W.visible_things(*gt, hfov=robot.hfov)
        rec = {'id': s['id'], 'pose_requested': [x, y, yaw], 'pose_actual': [round(v, 3) for v in gt],
               'room': W.room_of(gt[0], gt[1]),
               'visible': [{'name': t.name, 'label': t.label, 'distance': round(d, 2),
                            'bearing_deg': round(math.degrees(b), 1)} for t, d, b in vis],
               'question': s['question'], 'vqa_expect': s['vqa_expect'], 'checked_manually': False}
        with open(os.path.join(out, f"{s['id']}.json"), 'w', encoding='utf-8') as f:
            json.dump(rec, f, indent=2)
        print(f"{s['id']}: saved, pose err {math.hypot(gt[0] - x, gt[1] - y):.2f} m, "
              f"visible {[v['label'] for v in rec['visible']]}")
    robot.shutdown()
    rclpy.try_shutdown()
    print(f'\nDone. Review the images in {out} and fix the "visible" lists if needed '
          '(set "checked_manually": true).')


if __name__ == '__main__':
    main()
