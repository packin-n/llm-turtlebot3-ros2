"""Offline unit tests (no ROS, no API keys):  python3 -m pytest test/ -q

Contribution: Chen ZiHan and Qiu Yuxin (joint).
"""
import json
import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hri_robot import world_layout as W  # noqa: E402
from hri_robot.approach import ApproachController  # noqa: E402
from hri_robot.command_parser import CommandParser  # noqa: E402
from hri_robot.command_schema import CommandError, validate_command  # noqa: E402
from hri_robot.config import load_configs  # noqa: E402
from hri_robot.grounding import VLMGrounder, to_pixels  # noqa: E402
from hri_robot.llm_client import CallLogger, MockClient, extract_json  # noqa: E402
from hri_robot.mock_robot import MockRobot, make_mock_responder  # noqa: E402
from hri_robot.navigator import map_to_world, world_to_map  # noqa: E402

ROOMS = {1: {'name': 'living room'}, 2: {'name': 'kitchen'}, 3: {'name': 'dining room'}, 4: {'name': 'bedroom'},
         5: {'name': 'study'}}


# ---- schema / JSON ------------------------------------------------------
def test_extract_json_variants():
    assert extract_json('{"a": 1}') == {'a': 1}
    assert extract_json('```json\n{"a": 2}\n```') == {'a': 2}
    assert extract_json('Sure! {"a": "x}\\"y"} done') == {'a': 'x}"y'}
    with pytest.raises(ValueError):
        extract_json('no json here')


def test_validate_goto_and_invalid_room():
    assert validate_command({'action': 'goto_room', 'room': '3'}, [1, 2, 3, 4]) == \
        {'action': 'goto_room', 'room': 3, 'describe_on_arrival': False}
    assert validate_command({'action': 'goto_room', 'room': 'three', 'describe_on_arrival': 'true'},
                            [1, 2, 3, 4])['describe_on_arrival'] is True
    c = validate_command({'action': 'goto_room', 'room': 99}, [1, 2, 3, 4])
    assert c['action'] == 'chat' and c['rejected'] and 'Room 99' in c['reply']


def test_validate_rejects_malformed():
    for bad in ({'action': 'fly'}, {'action': 'approach', 'object': ''}, 'text', [{}, {}],
                {'action': 'goto_room', 'room': True}):
        with pytest.raises(CommandError):
            validate_command(bad, [1, 2, 3, 4])
    assert validate_command({'action': 'approach', 'object': 'The Blue Mug.'}, [1])['object'] == 'blue mug'
    assert validate_command({'action': 'describe', 'question': 'null'}, [1])['question'] is None


def test_parser_repairs_bad_output():
    replies = iter(['I think you want room 3', '{"action": "goto_room", "room": 3}'])
    p = CommandParser(MockClient(responder=lambda m, i, s: next(replies)), ROOMS)
    r = p.parse('go to room three')
    assert r.command['action'] == 'goto_room' and r.attempts == 2 and r.error is None


def test_parser_gives_up_gracefully_and_includes_context():
    seen = {}

    def responder(m, i, s):
        seen.setdefault('msg', m[-1]['content'])
        return 'garbage'
    p = CommandParser(MockClient(responder=responder), ROOMS)
    r = p.parse('move to it', transcript=[('User', 'what is there?'), ('Robot', 'a blue mug')],
                state={'current_room': 'Room 3 (dining room)'})
    assert r.command['action'] == 'chat' and r.error
    assert 'a blue mug' in seen['msg'] and 'Room 3' in seen['msg']
    assert 'Room 1: living room' in p.system_prompt
    assert p.parse('   ').command['action'] == 'chat'


# ---- geometry / frames ----------------------------------------------------
def test_frame_round_trip():
    origin = (-2.0, -2.0, 0.3)
    for pose in [(2.0, 2.0, 0.785), (-3.1, 1.2, -2.0)]:
        back = map_to_world(*world_to_map(*pose, origin), origin)
        assert all(abs(a - b) < 1e-9 for a, b in zip(back, pose))


def test_rooms_config_matches_layout():
    cfg = load_configs()['rooms']
    for n, r in cfg['rooms'].items():
        gx, gy, gyaw = W.ROOMS[n]['goal']
        assert (r['x'], r['y']) == (gx, gy) and abs(r['yaw'] - gyaw) < 1e-6
        assert W.room_of(r['x'], r['y']) == n
    assert tuple(cfg['map_origin_in_world']) == W.SPAWN


def test_room_goals_are_free_and_objects_in_their_rooms():
    obs = W.lidar_obstacles()
    for n, r in W.ROOMS.items():
        x, y, _ = r['goal']
        assert min(W.raycast(x, y, a / 20 * 2 * math.pi, 5, obs) for a in range(20)) > 0.5
    for t in W.THINGS:
        assert W.room_of(t.x, t.y) == t.room, t.name


def test_bbox_conversion_conventions():
    # gemini: [ymin, xmin, ymax, xmax] / 1000
    assert to_pixels('gemini', {'box_2d': [100, 250, 500, 750]}, 640, 480) == (160.0, 48.0, 480.0, 240.0)
    assert to_pixels('generic', {'bbox': [250, 100, 750, 500]}, 640, 480) == (160.0, 48.0, 480.0, 240.0)
    assert to_pixels('qwen', {'bbox_2d': [750, 500, 250, 100]}, 640, 480) == (160.0, 48.0, 480.0, 240.0)
    assert to_pixels('generic', {'bbox': [1, 1, 2, 2]}, 640, 480) is None


def test_grounder_parses_not_found_and_list():
    img = MockRobot().wait_for_fresh_frame()
    g = VLMGrounder(MockClient(responder=lambda m, i, s: '{"found": false}'), 'generic', debug_dir=None)
    assert not g.locate(img, 'cup').found
    g = VLMGrounder(MockClient(responder=lambda m, i, s: '[{"bbox_2d": [0, 0, 500, 500], "label": "cup"}]'),
                    'qwen', debug_dir=None)
    d = g.locate(img, 'cup')
    assert d.found and d.bbox == (0.0, 0.0, 320.0, 240.0)


# ---- approach on the mock robot ---------------------------------------------
def _approach(start, target):
    robot = MockRobot(*start)
    responder = make_mock_responder(robot, {k: v['name'] for k, v in ROOMS.items()})
    ctl = ApproachController(robot, VLMGrounder(MockClient(responder=responder), 'generic', debug_dir=None),
                             log=lambda *a: None)
    return robot, ctl.run(target)


@pytest.mark.parametrize('start,target,name', [
    (W.ROOMS[3]['goal'], 'blue mug', 'blue_mug'),
    (W.ROOMS[3]['goal'], 'red ball', 'red_ball'),             # not initially visible -> search
    (W.ROOMS[3]['goal'], 'wooden chair', 'chair'),
    (W.ROOMS[1]['goal'], 'cardboard box', 'cardboard_box'),
    (W.ROOMS[2]['goal'], 'traffic cone', 'traffic_cone'),
    (W.ROOMS[2]['goal'], 'trash bin', 'trash_bin'),
    ((-2.8, 1.2, -0.3), 'potted plant', 'potted_plant'),
    (W.ROOMS[5]['goal'], 'desk', 'desk'),
    (W.ROOMS[5]['goal'], 'floor lamp', 'floor_lamp'),       # behind the robot -> search
])
def test_approach_reaches_target(start, target, name):
    robot, res = _approach(start, target)
    t = W.THINGS_BY_NAME[name]
    gap = W.surface_distance(t, robot.x, robot.y)
    assert res.success, res
    assert not robot.collided
    assert gap < 0.8, f'{name}: surface gap {gap:.2f} m'
    assert math.hypot(t.x - robot.x, t.y - robot.y) > 0.2


def test_approach_search_then_fail_when_absent():
    robot, res = _approach(W.ROOMS[4]['goal'], 'red ball')
    assert not res.success and res.reason == 'not found after a full turn'
    assert res.searched_deg >= 359 and res.initially_visible is False


def test_red_ball_not_visible_from_room3_goal():
    names = [t.name for t, _, _ in W.visible_things(*W.ROOMS[3]['goal'])]
    assert 'red_ball' not in names and 'blue_mug' in names


# ---- integrated dialogue on the mock ------------------------------------------
def test_reference_dialogue_mock(tmp_path):
    from hri_robot.dialogue_manager import build_system, make_arg_parser
    args = make_arg_parser().parse_args(['--mock', '--log-dir', str(tmp_path)])
    dm, _ = build_system(args, load_configs(), log=lambda *a: None)
    r1 = dm.handle_turn('Go to Room 3 and have a look. What can you see?')
    assert r1.command == {'action': 'goto_room', 'room': 3, 'describe_on_arrival': True}
    assert 'arrived in Room 3' in r1.reply and 'blue mug' in r1.reply
    r2 = dm.handle_turn('Move to the mug.')
    assert r2.command['action'] == 'approach' and 'next to the mug' in r2.reply
    r3 = dm.handle_turn('Is there anything on the floor?')
    assert r3.command['action'] == 'describe' and r3.command['question']
    r4 = dm.handle_turn('go to room 99')
    assert r4.command['action'] == 'chat'
    r5 = dm.handle_turn('find the room with a bed')
    assert 'Room 4' in r5.reply
    lines = (tmp_path / 'turns.jsonl').read_text().strip().splitlines()
    assert len(lines) == 5 and json.loads(lines[0])['stages']['navigate']['ok']
    assert dm.calls.totals()['calls'] > 5
    assert CallLogger  # imported for type coverage
