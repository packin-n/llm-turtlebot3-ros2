"""JSON command schema between the dialogue manager and the robot.

Contribution: Chen ZiHan - Task 2.i.

Every user turn is translated into exactly ONE of these objects:

  {"action": "goto_room",  "room": int, "describe_on_arrival": bool}
  {"action": "describe",   "question": str | null, "look_around": bool}
  {"action": "approach",   "object": str}
  {"action": "find_room",  "description": str}          (bonus: no room numbers)
  {"action": "stop"}
  {"action": "chat",       "reply": str}

The LLM output is never trusted blindly: `validate_command` normalises the
types and turns anything invalid (unknown action, non-existent room, empty
object) into a `chat` clarification.  This second, deterministic check is
what guarantees that "go to Room 99" can never reach Nav2.
"""
from __future__ import annotations

import re

ACTIONS = ('goto_room', 'describe', 'approach', 'find_room', 'stop', 'chat')

COMMAND_JSON_SCHEMA = {
    'type': 'object',
    'properties': {
        'action': {'type': 'string', 'enum': list(ACTIONS)},
        'room': {'type': 'integer'},
        'describe_on_arrival': {'type': 'boolean'},
        'question': {'type': ['string', 'null']},
        'look_around': {'type': 'boolean'},
        'object': {'type': 'string'},
        'description': {'type': 'string'},
        'reply': {'type': 'string'},
    },
    'required': ['action'],
}

_WORDS = {'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5, 'first': 1, 'second': 2,
          'third': 3, 'fourth': 4, 'fifth': 5}


class CommandError(ValueError):
    pass


def _to_bool(v, default=False):
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        return v.strip().lower() in ('true', 'yes', '1')
    if v is None:
        return default
    return bool(v)


def _to_int(v):
    if isinstance(v, bool):
        raise CommandError('room must be a number')
    if isinstance(v, (int, float)) and float(v).is_integer():
        return int(v)
    if isinstance(v, str):
        s = v.strip().lower().replace('room', '').strip()
        if s.lstrip('-').isdigit():
            return int(s)
        if s in _WORDS:
            return _WORDS[s]
    raise CommandError(f'room {v!r} is not a room number')


def _clean_object(s: str) -> str:
    s = re.sub(r'^(the|a|an|that|this)\s+', '', s.strip().lower())
    return s.strip(' .!?')


def rooms_phrase(valid_rooms) -> str:
    rs = sorted(valid_rooms)
    return ', '.join(f'Room {r}' for r in rs[:-1]) + f' or Room {rs[-1]}' if len(rs) > 1 else f'Room {rs[0]}'


def validate_command(cmd, valid_rooms) -> dict:
    """Normalise a parsed command.  Raises CommandError for malformed output
    (the parser then re-asks the LLM); returns a `chat` command for requests
    that are well-formed but not executable (e.g. unknown room)."""
    if isinstance(cmd, list):
        if len(cmd) != 1:
            raise CommandError('expected exactly one JSON object, got a list')
        cmd = cmd[0]
    if not isinstance(cmd, dict):
        raise CommandError('expected a JSON object')
    action = str(cmd.get('action', '')).strip().lower()
    if action not in ACTIONS:
        raise CommandError(f'unknown action {action!r}; use one of {", ".join(ACTIONS)}')

    if action == 'goto_room':
        room = _to_int(cmd.get('room'))
        if room not in valid_rooms:
            return {'action': 'chat', 'rejected': True,
                    'reply': f'There is no Room {room} in this house. '
                             f'I can go to {rooms_phrase(valid_rooms)}. Which one did you mean?'}
        return {'action': 'goto_room', 'room': room,
                'describe_on_arrival': _to_bool(cmd.get('describe_on_arrival'), False)}

    if action == 'describe':
        q = cmd.get('question')
        q = q.strip() if isinstance(q, str) and q.strip() and q.strip().lower() != 'null' else None
        return {'action': 'describe', 'question': q, 'look_around': _to_bool(cmd.get('look_around'), False)}

    if action == 'approach':
        obj = cmd.get('object')
        if not isinstance(obj, str) or not _clean_object(obj):
            raise CommandError('approach needs a non-empty "object"')
        return {'action': 'approach', 'object': _clean_object(obj)}

    if action == 'find_room':
        d = cmd.get('description')
        if not isinstance(d, str) or not d.strip():
            raise CommandError('find_room needs a non-empty "description"')
        return {'action': 'find_room', 'description': d.strip()}

    if action == 'stop':
        return {'action': 'stop'}

    reply = cmd.get('reply')
    if not isinstance(reply, str) or not reply.strip():
        reply = "Sorry, I didn't understand. I can go to a room, describe what I see, or move to an object."
    return {'action': 'chat', 'reply': reply.strip()}


def command_summary(cmd: dict) -> str:
    a = cmd['action']
    if a == 'goto_room':
        return f"goto_room(room={cmd['room']}, describe={cmd['describe_on_arrival']})"
    if a == 'describe':
        return f"describe(question={cmd['question']!r}, look_around={cmd['look_around']})"
    if a == 'approach':
        return f"approach(object={cmd['object']!r})"
    if a == 'find_room':
        return f"find_room({cmd['description']!r})"
    if a == 'chat':
        return 'chat' + ('(rejected)' if cmd.get('rejected') else '')
    return a
