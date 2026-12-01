#!/usr/bin/env python3
"""Task 5.ii - randomised end-to-end evaluation (ALL).

Needs the simulation AND Nav2 (use scripts/sim_nav.sh).  Each trial is
two user turns sent through the real DialogueManager.handle_turn():
    1. "go to room R and look"   (random room != current, random phrasing)
    2. "move to the OBJECT"      (random object in room R, random phrasing)
The robot continues from wherever the previous trial ended (no teleport), so
targets are often not initially visible.

Success definitions (also printed in the report header):
  parsing      turn 1 -> goto_room(R, describe_on_arrival=true) and
               turn 2 -> approach(object phrase containing a keyword of OBJECT)
  navigation   Nav2 SUCCEEDED and the true robot position is inside room R
               and within 0.5 m of the room's goal pose
  description  the arrival description mentions >= 1 object of room R and
               no object that is absent from room R (keyword scoring)
  approach     controller success, true surface gap <= 0.8 m, no contact
  end-to-end   all four stages succeeded
Example:
    python3 eval/eval_e2e.py --trials 20 --seed 1 --parser qwen_flash --vlm gemma4 --grounder qwen_flash
    python3 eval/eval_e2e.py --mock --trials 20                # dry run of this script
"""
import argparse
import math
import os
import random

from common import RESULTS, fmt_rate, mean, md_table, pct, rate, save_report, stamp, write_csv
from eval_approach import ContactMonitor
from eval_vlm import VOCAB, mentioned
from hri_robot import world_layout as W
from hri_robot.config import load_configs
from hri_robot.dialogue_manager import build_system, make_arg_parser

NUM = {1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five'}
ORD = {1: 'first', 2: 'second', 3: 'third', 4: 'fourth', 5: 'fifth'}
GOTO = ['Go to Room {n} and have a look. What can you see?',
        'Could you check room {w} please and tell me what is there?',
        'Head over to the {name} and describe what you see.',
        'Please drive to the {o} room and look around.',
        'Take a look inside room number {n}.',
        'Go and see what is in room {w}.']
APPROACH = ['Move to the {obj}.', 'Drive up to the {obj}, please.', 'Can you go near the {obj}?',
            'Approach the {obj}.', 'Get close to the {obj}.', 'Go next to the {obj}.']
PHRASES = {'blue_mug': ['mug', 'blue mug', 'cup'], 'red_ball': ['ball', 'red ball'], 'chair': ['chair', 'wooden chair'],
           'table': ['table', 'coffee table'], 'cardboard_box': ['box', 'cardboard box'], 'sofa': ['sofa', 'couch'],
           'traffic_cone': ['cone', 'orange cone'], 'trash_bin': ['bin', 'trash bin'],
           'bed': ['bed'], 'potted_plant': ['plant', 'potted plant'], 'desk': ['desk', 'white desk'],
           'bookshelf': ['bookshelf', 'shelf'], 'floor_lamp': ['lamp', 'floor lamp']}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--trials', type=int, default=20)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--parser')
    ap.add_argument('--vlm')
    ap.add_argument('--grounder')
    ap.add_argument('--mock', action='store_true')
    ap.add_argument('--goal-tolerance', type=float, default=0.5)
    ap.add_argument('--success-gap', type=float, default=0.8)
    ap.add_argument('--contact-range', type=float, default=0.17, help='lidar reading counted as contact')
    args = ap.parse_args()
    ts = stamp()
    log_dir = os.path.join(RESULTS, f'e2e_{ts}')
    dm_args = ['--log-dir', log_dir]
    for k in ('parser', 'vlm', 'grounder'):
        if getattr(args, k):
            dm_args += [f'--{k}', getattr(args, k)]
    if args.mock:
        dm_args.append('--mock')
    cfgs = load_configs()
    dm, ctx = build_system(make_arg_parser().parse_args(dm_args), cfgs)
    rooms = cfgs['rooms']['rooms']
    if args.mock:
        truth = dm.robot.true_pose
    else:
        from hri_robot.gz_tools import model_pose
        truth = model_pose

    rng = random.Random(args.seed)
    rows = []
    for i in range(args.trials):
        room = rng.choice([r for r in rooms if r != dm.current_room])
        thing = rng.choice([t for t in W.THINGS if t.room == room and t.target and t.name in PHRASES])
        phrase = rng.choice(PHRASES[thing.name])
        u1 = rng.choice(GOTO).format(n=room, w=NUM[room], o=ORD[room], name=rooms[room]['name'])
        u2 = rng.choice(APPROACH).format(obj=phrase)
        print(f'\n=== trial {i + 1}/{args.trials}: room {room}, {thing.name}\nUser: {u1}')
        n0 = len(dm.calls.records)

        t1 = dm.handle_turn(u1)
        print(f'Robot: {t1.reply}')
        gt_nav = truth()
        c1 = t1.command
        parse1 = c1.get('action') == 'goto_room' and c1.get('room') == room and c1.get('describe_on_arrival')
        gx, gy = rooms[room]['x'], rooms[room]['y']
        nav_ok = bool(t1.stages.get('navigate', {}).get('ok')) and gt_nav is not None and \
            W.room_of(gt_nav[0], gt_nav[1]) == room and math.hypot(gt_nav[0] - gx, gt_nav[1] - gy) <= args.goal_tolerance
        in_room = [t.name for t in W.THINGS if t.room == room]
        desc_text = t1.reply
        mentioned_in = [n for n in in_room if mentioned(desc_text, VOCAB[n])]
        covered = {w for n in mentioned_in for w in VOCAB[n]}
        halluc = [n for n, words in VOCAB.items() if n not in in_room
                  and mentioned(desc_text, [w for w in words if w not in covered])]
        desc_ok = 'describe' in t1.stages and bool(mentioned_in) and not halluc

        print(f'User: {u2}')
        mon = ContactMonitor(dm.robot)
        if not args.mock:
            mon.start()
        t2 = dm.handle_turn(u2)
        mon.running = False
        print(f'Robot: {t2.reply}')
        gt_end = truth()
        c2 = t2.command
        parse2 = c2.get('action') == 'approach' and any(w in c2.get('object', '') for w in VOCAB[thing.name])
        st = t2.stages.get('approach', {})
        gap = W.surface_distance(thing, gt_end[0], gt_end[1]) if gt_end else None
        contact = dm.robot.collided if args.mock else mon.min_range < args.contact_range
        appr_ok = bool(st.get('ok')) and gap is not None and gap <= args.success_gap and not contact
        calls = dm.calls.totals(n0)
        stage_lat = {k: v.get('latency_s') for t in (t1, t2) for k, v in t.stages.items()
                     if isinstance(v, dict) and k != 'parse'}
        row = {'trial': i + 1, 'room': room, 'object': thing.name, 'u1': u1, 'u2': u2,
               'parse_ok': bool(parse1 and parse2), 'nav_ok': nav_ok, 'desc_ok': desc_ok, 'approach_ok': appr_ok,
               'e2e_ok': bool(parse1 and parse2 and nav_ok and desc_ok and appr_ok),
               'nav_status': t1.stages.get('navigate', {}).get('status'),
               'nav_err_m': round(math.hypot(gt_nav[0] - gx, gt_nav[1] - gy), 2) if gt_nav else None,
               'desc_mentioned': mentioned_in, 'desc_halluc': halluc,
               'initially_visible': st.get('initially_visible'), 'approach_reason': st.get('reason'),
               'final_gap_m': round(gap, 2) if gap is not None else None, 'contact': contact,
               'parse_s': (t1.stages['parse']['latency_s'] + t2.stages['parse']['latency_s']) / 2,
               'navigate_s': stage_lat.get('navigate'), 'describe_s': stage_lat.get('describe'),
               'approach_s': stage_lat.get('approach'), 'turn1_s': t1.total_s, 'turn2_s': t2.total_s,
               'calls': calls['calls'], 'cost_usd': calls['cost_usd'], 'description': desc_text,
               'reply2': t2.reply}
        rows.append(row)
        print(f"-> parse {row['parse_ok']} nav {nav_ok} desc {desc_ok} approach {appr_ok} "
              f"(gap {row['final_gap_m']}) e2e {row['e2e_ok']}")
    write_csv(os.path.join(RESULTS, f'e2e_{ts}.csv'), rows)

    def lat(k):
        xs = [r[k] for r in rows if r[k] is not None]
        return f'{mean(xs):.1f} / {pct(xs, 90):.1f}' if xs else 'n/a'
    total_cost = sum(r['cost_usd'] for r in rows)
    lines = [f'# End-to-end evaluation ({ts})', '',
             f'{len(rows)} randomised trials (seed {args.seed}); models: parser={dm.parser.client.model}, '
             f'vlm={dm.describer.client.model}, grounder={dm.approacher.grounder.client.model}.', '',
             'Success: parsing = both turns parsed to the expected command; navigation = Nav2 SUCCEEDED and the '
             f'true pose is in the target room within {args.goal_tolerance} m of its goal; description = mentions '
             '>= 1 object of that room and none that is absent; approach = controller success, true surface gap '
             f'<= {args.success_gap} m and no contact; end-to-end = all four.', '',
             md_table(['stage', 'success', 'latency mean / p90 [s]'], [
                 ['parsing', fmt_rate(rate(r['parse_ok'] for r in rows)), lat('parse_s')],
                 ['navigation', fmt_rate(rate(r['nav_ok'] for r in rows)), lat('navigate_s')],
                 ['description', fmt_rate(rate(r['desc_ok'] for r in rows)), lat('describe_s')],
                 ['approach', fmt_rate(rate(r['approach_ok'] for r in rows)), lat('approach_s')],
                 ['end-to-end', fmt_rate(rate(r['e2e_ok'] for r in rows)),
                  f"{mean([r['turn1_s'] + r['turn2_s'] for r in rows]):.1f} (two turns)"]]),
             '', f"Model calls: {sum(r['calls'] for r in rows)}, total list-price API cost: "
                 f"USD {total_cost:.4f} (USD {total_cost / max(1, len(rows)):.4f} per trial). "
                 f"Targets not visible when the approach started: "
                 f"{sum(r['initially_visible'] is False for r in rows)}/{len(rows)}.", '',
             md_table(['#', 'room', 'object', 'parse', 'nav', 'desc', 'approach', 'gap [m]', 'reason', 'halluc.'],
                      [[r['trial'], r['room'], r['object'], r['parse_ok'], r['nav_ok'], r['desc_ok'],
                        r['approach_ok'], r['final_gap_m'], r['approach_reason'], ', '.join(r['desc_halluc'])]
                       for r in rows])]
    save_report(f'e2e_{ts}.md', '\n'.join(lines) + '\n')
    dm.robot.stop()
    if 'rclpy' in ctx:
        dm.nav.shutdown()
        dm.robot.shutdown()
        ctx['rclpy'].try_shutdown()


if __name__ == '__main__':
    main()
