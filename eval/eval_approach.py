#!/usr/bin/env python3
"""Task 4.iii - evaluate visual grounding + object approach (Qiu Yuxin).

Needs the simulation (five_rooms.launch.py), NOT Nav2.  Each trial teleports
the robot to its start pose and runs the same ApproachController the dialogue
manager uses.  Ground truth (gz) is used only for scoring:
  grounding correct  the true object bearing lies inside the returned box
                     (checked for every VLM answer that reported "found")
  approach success   controller reports success AND surface gap <= 0.8 m
                     AND no lidar reading below contact_range during the trial
  final distance     centre distance and surface gap from the true pose
Example:
    python3 eval/eval_approach.py --grounder qwen_flash
    python3 eval/eval_approach.py --mock            # offline dry run of this script
"""
import argparse
import math
import os
import threading
import time

import yaml

from common import EVAL_DIR, RESULTS, fmt_rate, mean, md_table, rate, save_report, stamp, write_csv
from hri_robot import world_layout as W
from hri_robot.approach import ApproachController
from hri_robot.config import load_configs
from hri_robot.grounding import VLMGrounder
from hri_robot.llm_client import CallLogger, make_client


class RecordingGrounder:
    """Wraps a grounder and stores (odometry pose, detection, image width) per query."""

    def __init__(self, inner, robot):
        self.inner, self.robot, self.records = inner, robot, []

    def locate(self, image, target):
        d = self.inner.locate(image, target)
        self.records.append((self.robot.pose(), d, image.shape[1]))
        return d


class ContactMonitor(threading.Thread):
    def __init__(self, robot, period=0.05):
        super().__init__(daemon=True)
        self.robot, self.period, self.min_range, self.running = robot, period, math.inf, True

    def run(self):
        while self.running:
            self.min_range = min(self.min_range, self.robot.range_in_sector(0.0, math.pi))
            time.sleep(self.period)


def compose(gt0, odom0, odom):
    """World pose now = world pose at start (+) odometry motion since start."""
    dx, dy = odom[0] - odom0[0], odom[1] - odom0[1]
    c, s = math.cos(-odom0[2]), math.sin(-odom0[2])
    lx, ly = c * dx - s * dy, s * dx + c * dy
    c, s = math.cos(gt0[2]), math.sin(gt0[2])
    return gt0[0] + c * lx - s * ly, gt0[1] + s * lx + c * ly, W.wrap(gt0[2] + odom[2] - odom0[2])


def grounding_correct(thing, world_pose, bbox, width, fx):
    bearing = W.wrap(math.atan2(thing.y - world_pose[1], thing.x - world_pose[0]) - world_pose[2])
    u = width / 2 - fx * math.tan(bearing)                 # true centre column
    margin = max(15.0, 0.15 * (bbox[2] - bbox[0]))
    return abs(bearing) < math.radians(40) and bbox[0] - margin <= u <= bbox[2] + margin


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--grounder', default='qwen_flash')
    ap.add_argument('--only', nargs='*')
    ap.add_argument('--mock', action='store_true')
    args = ap.parse_args()
    cfgs = load_configs()
    spec = yaml.safe_load(open(os.path.join(EVAL_DIR, 'approach_trials.yaml'), encoding='utf-8'))
    trials = [t for t in spec['trials'] if not args.only or t['id'] in args.only]
    ts = stamp()
    logger = CallLogger(os.path.join(RESULTS, f'approach_calls_{ts}.jsonl'))

    if args.mock:
        from hri_robot.mock_robot import MockRobot, make_mock_responder
        robot = MockRobot()
        client = make_client({'provider': 'mock', 'responder': make_mock_responder(robot, {})}, logger)
        style = 'generic'
        teleport = lambda x, y, yaw: robot.teleport(x, y, yaw) or True   # noqa: E731
        truth = robot.true_pose
    else:
        import rclpy
        from hri_robot.gz_tools import model_pose, set_model_pose
        from hri_robot.robot_interface import RobotInterface
        rclpy.init()
        robot = RobotInterface(cfgs['robot'])
        if not robot.wait_until_ready(30):
            raise SystemExit('sensors not ready - is the simulation running?')
        prof = cfgs['models']['profiles'][args.grounder]
        client = make_client(prof['grounder'], logger, cfgs['models'].get('pricing'))
        style = prof.get('grounding_style', 'generic')
        teleport, truth = set_model_pose, model_pose

    rows = []
    for t in trials:
        thing = W.THINGS_BY_NAME[t['object']]
        robot.stop()
        if not teleport(*t['start']):
            print(f"{t['id']}: teleport failed")
            continue
        time.sleep(0.2 if args.mock else 2.0)
        gt0 = truth() or tuple(t['start'])
        odom0 = robot.pose()
        visible0 = thing.name in [v[0].name for v in W.visible_things(*gt0, hfov=robot.hfov)]
        grounder = RecordingGrounder(VLMGrounder(client, style, debug_dir=os.path.join(RESULTS, f'grounding_{ts}', t['id'])), robot)
        ctl = ApproachController(robot, grounder, cfgs['robot'].get('approach', {}),
                                 log=lambda m, _id=t['id']: print(f'  {_id} {m}'))
        mon = ContactMonitor(robot)
        if not args.mock:
            mon.start()
        n0 = len(logger.records)
        res = ctl.run(t['target'])
        mon.running = False
        time.sleep(0.1 if args.mock else 1.0)
        gt1 = truth() or compose(gt0, odom0, robot.pose())
        found = [(p, d, w) for p, d, w in grounder.records if d.found]
        checks = [grounding_correct(thing, compose(gt0, odom0, p), d.bbox, w, robot.focal_px(w)) for p, d, w in found]
        centre = math.hypot(thing.x - gt1[0], thing.y - gt1[1])
        gap = W.surface_distance(thing, gt1[0], gt1[1])
        contact = (getattr(robot, 'collided', False) if args.mock
                   else mon.min_range < spec.get('contact_range_m', 0.17))
        success = res.success and gap <= spec.get('success_gap_m', 0.8) and not contact
        calls = logger.totals(n0)
        rows.append({'id': t['id'], 'target': t['target'], 'object': thing.name, 'visible_at_start': visible0,
                     'initially_detected': res.initially_visible, 'queries': res.queries,
                     'grounding_answers': len(found), 'grounding_correct': sum(checks),
                     'grounding_first_ok': checks[0] if checks else None,
                     'controller_success': res.success, 'reason': res.reason, 'searched_deg': res.searched_deg,
                     'final_centre_m': round(centre, 2), 'final_gap_m': round(gap, 2),
                     'lidar_final_m': round(res.final_range, 2) if math.isfinite(res.final_range) else None,
                     'min_lidar_m': round(mon.min_range, 3) if math.isfinite(mon.min_range) else None,
                     'contact': contact, 'success': success, 'duration_s': round(res.duration_s, 1),
                     'vlm_latency_s': round(calls['latency_s'], 2), 'cost_usd': calls['cost_usd']})
        print(f"{t['id']} {t['target']:18s} success={success} reason={res.reason} gap={gap:.2f} m "
              f"grounding {sum(checks)}/{len(found)} queries={res.queries} t={res.duration_s:.0f}s")
    robot.stop()
    write_csv(os.path.join(RESULTS, f'approach_{ts}.csv'), rows)

    n_q = sum(r['grounding_answers'] for r in rows)
    lines = [f'# Grounding and approach evaluation ({ts}, grounder: {client.model})', '',
             md_table(['metric', 'value'], [
                 ['trials', len(rows)],
                 ['target not visible at start', sum(not r['visible_at_start'] for r in rows)],
                 ['grounding accuracy (all answers)', fmt_rate((sum(r['grounding_correct'] for r in rows), n_q))],
                 ['grounding accuracy (first detection)', fmt_rate(rate(r['grounding_first_ok'] for r in rows))],
                 ['false "not visible" at start', sum(bool(r['visible_at_start'] and not r['initially_detected'])
                                                        for r in rows)],
                 ['approach success', fmt_rate(rate(r['success'] for r in rows))],
                 ['contacts', sum(r['contact'] for r in rows)],
                 ['mean final gap (successful) [m]', f"{mean(r['final_gap_m'] for r in rows if r['success']):.2f}"],
                 ['mean duration [s]', f"{mean(r['duration_s'] for r in rows):.1f}"],
                 ['mean VLM queries / trial', f"{mean(r['queries'] for r in rows):.1f}"],
                 ['total cost [USD]', f"{sum(r['cost_usd'] for r in rows):.4f}"]]),
             '', md_table(['id', 'target', 'visible at start', 'grounding ok', 'success', 'reason', 'gap [m]',
                           'centre [m]', 'min lidar [m]', 'time [s]', 'queries'],
                          [[r['id'], r['target'], r['visible_at_start'],
                            f"{r['grounding_correct']}/{r['grounding_answers']}", r['success'], r['reason'],
                            r['final_gap_m'], r['final_centre_m'], r['min_lidar_m'], r['duration_s'], r['queries']]
                           for r in rows])]
    save_report(f'approach_{ts}.md', '\n'.join(lines) + '\n')
    if not args.mock:
        robot.shutdown()
        import rclpy
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
