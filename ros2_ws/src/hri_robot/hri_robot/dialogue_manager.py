"""Integrated multi-turn HRI session: dialogue -> perception -> action -> dialogue.

Contribution: Chen ZiHan and Qiu Yuxin - Task 5.i integration.  Chat loop and history (Task 2.iii): Chen ZiHan.

Run (after sourcing the workspace, with the simulation and Nav2 running):
    ros2 run hri_robot dialogue_manager                   # default profile
    ros2 run hri_robot dialogue_manager --parser qwen_flash --vlm gemma4
    ros2 run hri_robot dialogue_manager --mock            # offline dry run
    ros2 run hri_robot dialogue_manager --gui             # chat window instead of the terminal

Each turn: ENTER -> LLM parser -> JSON command -> capability -> reply.
Ctrl+C while the robot is acting cancels the action and stops the robot;
Ctrl+C (or "quit") at the prompt ends the session.
Every turn is logged to logs/turns.jsonl (stage latencies, outcomes, cost).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import threading
import time
from dataclasses import dataclass, field

from .approach import ApproachController, approach_reply
from .command_parser import CommandParser
from .command_schema import command_summary
from .config import load_configs
from .grounding import VLMGrounder
from .llm_client import CallLogger, make_client, FallbackClient
from .navigator import describe_outcome

BANNER = """
==================================================================
 EE5112 Project 2 - VLM-powered assistant robot (TurtleBot3)
 Type a request and press ENTER.  Examples:
   Go to Room 3 and have a look. What can you see?
   Move to the cup.        Is there anything on the floor?
   Find the room with a bed.        quit
 Ctrl+C while the robot is moving = stop.
==================================================================
"""


@dataclass
class TurnResult:
    user: str
    reply: str
    command: dict
    stages: dict = field(default_factory=dict)      # stage -> {latency_s, ok, ...}
    cost_usd: float = 0.0
    total_s: float = 0.0


class DialogueManager:
    def __init__(self, robot, navigator, parser: CommandParser, describer, approacher: ApproachController,
                 rooms: dict, call_logger: CallLogger, turn_log: str | None = 'logs/turns.jsonl',
                 describe_on_arrival_always: bool = True, arrival_look_around: bool = True, log=print):
        self.robot = robot
        self.nav = navigator
        self.parser = parser
        self.describer = describer
        self.approacher = approacher
        self.rooms = rooms
        self.calls = call_logger
        self.turn_log = turn_log
        self.describe_on_arrival_always = describe_on_arrival_always
        self.arrival_look_around = arrival_look_around
        self.log = log
        self.transcript: list[tuple[str, str]] = []
        self.current_room = None
        self.previous_room = None
        self.last_target = None
        self.cancel = threading.Event()
        if turn_log:
            os.makedirs(os.path.dirname(os.path.abspath(turn_log)), exist_ok=True)

    # ------------------------------------------------------------------
    def state(self) -> dict:
        name = lambda r: f"Room {r} ({self.rooms[r]['name']})" if r else None  # noqa: E731
        return {'current_room': name(self.current_room) or 'unknown',
                'previous_room': name(self.previous_room),
                'last_object_target': self.last_target}

    def handle_turn(self, utterance: str) -> TurnResult:
        self.cancel.clear()
        n_calls = len(self.calls.records)
        t0 = time.perf_counter()
        pr = self.parser.parse(utterance, self.transcript, self.state())
        cmd = pr.command
        stages = {'parse': {'latency_s': pr.latency_s, 'ok': pr.error is None, 'attempts': pr.attempts,
                            'error': pr.error}}
        self.log(f'[cmd] {command_summary(cmd)}')
        try:
            reply = self.dispatch(cmd, stages)
        except Exception as e:  # noqa: BLE001 - keep the session alive
            self.robot.stop()
            reply = f'Sorry, something went wrong while doing that ({type(e).__name__}).'
            stages['error'] = str(e)
        self.transcript += [('User', utterance), ('Robot', reply)]
        tr = TurnResult(utterance, reply, cmd, stages, self.calls.totals(n_calls)['cost_usd'],
                        time.perf_counter() - t0)
        if self.turn_log:
            with open(self.turn_log, 'a', encoding='utf-8') as f:
                f.write(json.dumps({'ts': time.time(), 'session': self.calls.session, 'user': utterance,
                                    'reply': reply, 'command': cmd, 'stages': stages,
                                    'cost_usd': tr.cost_usd, 'total_s': tr.total_s}, default=str) + '\n')
        return tr

    def dispatch(self, cmd: dict, stages: dict) -> str:
        a = cmd['action']
        if a == 'goto_room':
            return self._goto(cmd['room'], cmd['describe_on_arrival'] or self.describe_on_arrival_always, stages)
        if a == 'describe':
            t = time.perf_counter()
            if cmd['question']:
                r = self.describer.answer(cmd['question'], look_around=cmd['look_around'], cancel=self.cancel)
                stages['vqa'] = {'latency_s': time.perf_counter() - t, 'ok': r.ok, 'views': r.n_views}
            else:
                r = self.describer.describe(look_around=cmd['look_around'], room=self.current_room,
                                            room_name=self._room_name(self.current_room), cancel=self.cancel)
                stages['describe'] = {'latency_s': time.perf_counter() - t, 'ok': r.ok, 'views': r.n_views}
            return r.text
        if a == 'approach':
            self.last_target = cmd['object']
            t = time.perf_counter()
            r = self.approacher.run(cmd['object'], cancel=self.cancel)
            stages['approach'] = {'latency_s': time.perf_counter() - t, 'ok': r.success, 'reason': r.reason,
                                  'queries': r.queries, 'searched_deg': r.searched_deg,
                                  'initially_visible': r.initially_visible,
                                  'final_range': r.final_range if math.isfinite(r.final_range) else None}
            return approach_reply(cmd['object'], r)
        if a == 'find_room':
            return self._find_room(cmd['description'], stages)
        if a == 'stop':
            self.nav.cancel()
            self.robot.stop()
            return 'Stopped. What should I do next?'
        return cmd['reply']

    def _room_name(self, r):
        return self.rooms[r]['name'] if r in self.rooms else None

    def _goto(self, room, describe, stages) -> str:
        t = time.perf_counter()
        if room == self.current_room:
            reply = f"I'm already in Room {room}."
            stages['navigate'] = {'latency_s': 0.0, 'ok': True, 'status': 'ALREADY_THERE'}
        else:
            out = self.nav.goto_room(room, cancel=self.cancel)
            stages['navigate'] = {'latency_s': time.perf_counter() - t, 'ok': out.ok, 'status': out.status,
                                  'attempts': out.attempts}
            reply = describe_outcome(out, self._room_name(room))
            if not out.ok:
                return reply
            self.previous_room, self.current_room = self.current_room, room
        if describe:
            t = time.perf_counter()
            r = self.describer.describe(look_around=self.arrival_look_around, room=room,
                                        room_name=self._room_name(room), cancel=self.cancel)
            stages['describe'] = {'latency_s': time.perf_counter() - t, 'ok': r.ok, 'views': r.n_views}
            reply += ' ' + r.text
        return reply

    def _find_room(self, description, stages) -> str:
        """Bonus: "no room numbers" mode - find a room by what it contains, using vision only."""
        t = time.perf_counter()
        order = sorted(self.rooms, key=lambda r: (r != self.current_room, r))
        for room in order:
            if self.cancel.is_set():
                return 'OK, I stopped searching.'
            if room != self.current_room:
                out = self.nav.goto_room(room, cancel=self.cancel)
                if not out.ok:
                    continue
                self.previous_room, self.current_room = self.current_room, room
            ok, evidence = self.describer.room_matches(description, cancel=self.cancel)
            self.log(f'[find_room] Room {room}: match={ok} ({evidence})')
            if ok:
                stages['find_room'] = {'latency_s': time.perf_counter() - t, 'ok': True, 'room': room}
                return f'I found it: Room {room} ({self._room_name(room)}) has {description}. {evidence}'
        stages['find_room'] = {'latency_s': time.perf_counter() - t, 'ok': False}
        return f'Sorry, I checked every room but could not find one with {description}.'

    # ------------------------------------------------------------------
    def run_turn_interruptible(self, utterance: str) -> TurnResult:
        """Run a turn in a worker thread so Ctrl+C can cancel the motion."""
        box = {}
        th = threading.Thread(target=lambda: box.setdefault('r', self.handle_turn(utterance)), daemon=True)
        th.start()
        while th.is_alive():
            try:
                th.join(0.2)
            except KeyboardInterrupt:
                print('\n[stop] cancelling current action ...')
                self.cancel.set()
                self.nav.cancel()
                self.robot.stop()
        return box.get('r')


def build_system(args, cfgs, log=print):
    """Create robot, navigator and capabilities according to CLI args."""
    rooms_cfg, robot_cfg, models_cfg = cfgs['rooms'], cfgs['robot'], cfgs['models']
    logger = CallLogger(os.path.join(args.log_dir, 'calls.jsonl'))
    pricing = models_cfg.get('pricing')
    profiles = models_cfg['profiles']
    ctx = {}
    if args.mock:
        from .mock_robot import MockNavigator, MockRobot, make_mock_responder
        robot = MockRobot()
        nav = MockNavigator(robot, rooms_cfg)
        responder = make_mock_responder(robot, {k: v['name'] for k, v in rooms_cfg['rooms'].items()})
        mk = lambda role: make_client({'provider': 'mock', 'responder': responder}, logger)  # noqa: E731
        style = 'generic'
    else:
        import rclpy
        from .navigator import RoomNavigator
        from .robot_interface import RobotInterface
        rclpy.init()
        robot = RobotInterface(robot_cfg)
        ctx['rclpy'] = rclpy
        log('[init] waiting for camera, scan and odometry ...')
        if not robot.wait_until_ready(60):
            log('[init] WARNING: some sensors are missing - check the simulation')
        nav = RoomNavigator(rooms_cfg, timeout_s=robot_cfg.get('nav_timeout_s', 180), log=log)
        if not args.no_nav:
            nav.start(set_initial_pose=not args.no_initial_pose)

        def mk(role):
            name = getattr(args, role) or models_cfg['defaults'][role]
            spec = dict(profiles[name][role])
            chain = [spec] + [dict(profiles[f][role]) for f in spec.pop('fallback', [])]
            clients = [make_client({k: v for k, v in s.items() if k != 'fallback'}, logger, pricing)
                       for s in chain]
            return clients[0] if len(clients) == 1 else FallbackClient(clients)
        gname = args.grounder or models_cfg['defaults']['grounder']
        style = profiles[gname].get('grounding_style', 'generic')

    rooms = {int(k): v for k, v in rooms_cfg['rooms'].items()}
    parser = CommandParser(mk('parser'), rooms, history_turns=robot_cfg.get('history_turns', 8))
    from .scene_describer import SceneDescriber
    describer = SceneDescriber(robot, mk('vlm'), robot_cfg.get('describe', {}),
                               debug_dir=os.path.join(args.log_dir, 'frames'), log=log)
    grounder = VLMGrounder(mk('grounder'), style, debug_dir=os.path.join(args.log_dir, 'grounding'))
    approacher = ApproachController(robot, grounder, robot_cfg.get('approach', {}), log=log)
    dm = DialogueManager(robot, nav, parser, describer, approacher, rooms, logger,
                         turn_log=os.path.join(args.log_dir, 'turns.jsonl'),
                         describe_on_arrival_always=robot_cfg.get('describe_on_arrival_always', False),
                         arrival_look_around=robot_cfg.get('arrival_look_around', True), log=log)
    dm.current_room = rooms_cfg.get('initial_room')
    return dm, ctx


def shutdown_system(dm, ctx):
    tot = dm.calls.totals()
    print(f"\nSession {dm.calls.session}: {tot['calls']} model calls, ${tot['cost_usd']:.4f} total")
    dm.robot.stop()
    if 'rclpy' in ctx:
        dm.nav.shutdown()
        dm.robot.shutdown()
        ctx['rclpy'].try_shutdown()


def make_arg_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config-dir', default=None, help='directory with rooms.yaml, robot.yaml, models.yaml')
    ap.add_argument('--parser', default=None, help='model profile for the command parser (qwen_flash|gemma4|...)')
    ap.add_argument('--vlm', default=None, help='model profile for description / VQA')
    ap.add_argument('--grounder', default=None, help='model profile for bounding boxes')
    ap.add_argument('--log-dir', default='logs')
    ap.add_argument('--mock', action='store_true', help='offline dry run without ROS or API keys')
    ap.add_argument('--no-nav', action='store_true', help='do not wait for Nav2 (describe/approach only)')
    ap.add_argument('--no-initial-pose', action='store_true', help='do not publish the AMCL initial pose')
    ap.add_argument('--voice', action='store_true', help='bonus: speech input (SpeechRecognition) + gTTS output')
    ap.add_argument('--gui', action='store_true', help='open a chat window instead of the terminal prompt')
    return ap


def main(argv=None):
    args = make_arg_parser().parse_args(argv if argv is not None else [a for a in sys.argv[1:]
                                                                          if not a.startswith('--ros-args')])
    cfgs = load_configs(args.config_dir)
    if args.gui:
        from .chat_gui import run_gui
        run_gui(args, cfgs, build_system, shutdown_system)
        return
    dm, ctx = build_system(args, cfgs)
    voice = None
    if args.voice:
        from .voice import VoiceIO
        try:
            voice = VoiceIO()
        except RuntimeError as e:
            print(f'[voice] {e}\n[voice] falling back to keyboard input.')
    print(BANNER)
    try:
        while True:
            try:
                if voice:
                    user = voice.listen()
                    print(f'You (voice): {user}')
                else:
                    user = input('You: ').strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if user.lower() in ('quit', 'exit', 'bye'):
                break
            if not user:
                continue
            tr = dm.run_turn_interruptible(user)
            if tr is None:
                print('Robot: (the action was interrupted)')
                continue
            print(f'Robot: {tr.reply}')
            print(f'       [{tr.total_s:.1f} s, ${tr.cost_usd:.4f}]')
            if voice:
                voice.say(tr.reply)
    finally:
        shutdown_system(dm, ctx)


if __name__ == '__main__':
    main()
