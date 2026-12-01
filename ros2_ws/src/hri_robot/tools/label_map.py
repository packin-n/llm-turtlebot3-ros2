#!/usr/bin/env python3
"""Draw room numbers and goal poses on a saved SLAM map (Task 1.iii figure).

Contribution: Chen ZiHan and Qiu Yuxin (joint).
    python3 tools/label_map.py ~/maps/five_rooms_reference.yaml -o floorplan_labelled.png
Coordinates: rooms.yaml / world_layout are in the world frame; the map frame
is placed with map_origin_in_world from rooms.yaml.
"""
import argparse
import math
import os
import sys

import cv2
import yaml

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PKG)

from hri_robot.config import load_configs  # noqa: E402
from hri_robot.navigator import world_to_map  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('map_yaml')
    ap.add_argument('-o', '--out', default='floorplan_labelled.png')
    ap.add_argument('--scale', type=int, default=4, help='image upscaling for readable labels')
    args = ap.parse_args()
    meta = yaml.safe_load(open(args.map_yaml))
    img = cv2.imread(os.path.join(os.path.dirname(os.path.abspath(args.map_yaml)), meta['image']),
                     cv2.IMREAD_GRAYSCALE)
    res, (ox, oy, _) = meta['resolution'], meta['origin']
    h = img.shape[0]
    s = args.scale
    img = cv2.cvtColor(cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
    rooms_cfg = load_configs()['rooms']
    origin = tuple(rooms_cfg['map_origin_in_world'])

    def px(wx, wy):
        mx, my, _ = world_to_map(wx, wy, 0.0, origin)
        return int(((mx - ox) / res) * s), int((h - (my - oy) / res) * s)

    font = cv2.FONT_HERSHEY_SIMPLEX
    for n, r in rooms_cfg['rooms'].items():
        p = px(r['x'], r['y'])
        q = px(r['x'] + 0.5 * math.cos(r['yaw']), r['y'] + 0.5 * math.sin(r['yaw']))
        cv2.arrowedLine(img, p, q, (0, 0, 220), 2, tipLength=0.3)
        cv2.circle(img, p, 6, (0, 0, 220), -1)
        cv2.putText(img, str(n), (p[0] - 10, p[1] + 34), font, 0.8, (0, 0, 180), 2, cv2.LINE_AA)
    sx, sy, _ = rooms_cfg['initial_pose_world']
    cv2.drawMarker(img, px(sx, sy), (0, 160, 0), cv2.MARKER_SQUARE, 16, 2)
    cv2.imwrite(args.out, img)
    print(f'saved {args.out}')


if __name__ == '__main__':
    main()
