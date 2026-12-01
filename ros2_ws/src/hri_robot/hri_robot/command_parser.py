"""LLM-based natural-language command parser (the dialogue manager's "brain").

Contribution: Chen ZiHan - Task 2.i / 2.iii / 2.iv.

Prompt design (documented in the report, Sec. Task 2):
  1. A system prompt that lists the rooms read from rooms.yaml (number, name,
     aliases), the robot's capabilities, the six JSON command forms and
     explicit numbered rules for paraphrases, invalid rooms, follow-ups and
     out-of-scope requests.
  2. Few-shot examples (user -> JSON) covering number words, ordinals,
     room names, visual questions, references ("it") and refusals.
  3. Each call carries a compact transcript of the conversation plus the
     robot state (current / previous room, last observation), so follow-up
     turns ("go back", "move to it") can be resolved.  The transcript is
     capped to the last N turns to bound cost.
  4. JSON mode is enabled on both providers; the reply is then validated by
     command_schema.validate_command.  On a malformed reply the model is
     re-asked once with the validation error (self-repair).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

from .command_schema import CommandError, rooms_phrase, validate_command
from .llm_client import BaseClient, extract_json

SYSTEM_TEMPLATE = """You are the command parser of a small wheeled indoor assistant robot (TurtleBot3) in a house.
The house has exactly these rooms:
{rooms}
The robot can: drive to one of these rooms; look through its front camera and describe what it sees or answer a question about it; drive up to an object it can see; search the rooms for one that matches a description; stop; and chat.

For EVERY user message reply with ONLY one JSON object (no markdown, no other text) in exactly one of these forms:
{{"action": "goto_room", "room": <int>, "describe_on_arrival": <true|false>}}
{{"action": "describe", "question": <string or null>, "look_around": <true|false>}}
{{"action": "approach", "object": "<short noun phrase with colour/attributes, e.g. red cup>"}}
{{"action": "find_room", "description": "<what the room must contain, e.g. a bed>"}}
{{"action": "stop"}}
{{"action": "chat", "reply": "<one or two sentences: answer, refusal or clarification question>"}}

Rules:
1. A room can be given as a digit, a number word or an ordinal ("room three", "the third room", "number 3") or by its name ("the kitchen"). Map it to goto_room with that number.
2. If the requested room number does not exist (e.g. Room 0, Room 6, Room 99) or the room is unclear, use chat and ask which of the existing rooms is meant. Never invent rooms.
3. describe_on_arrival is true when the user also wants the robot to look / check / say what it sees there; otherwise false.
4. Questions about the current view ("what can you see?", "is there anything on the floor?", "what colour is the cup?", "how many chairs are there?") -> describe. question is null for a general description, otherwise the user's question. look_around is true only if the user asks to look around / scan the whole room.
5. "move to / go to / approach / drive up to / go near the <object>" -> approach. Keep colour and type words, drop articles. Resolve "it", "that" and "the other one" from the conversation.
6. A room described by its contents without a number ("go to the room with the bed", "find a room that has a sofa") -> find_room. If the description is a known room name, use goto_room instead.
7. "stop", "halt", "cancel", "freeze", "wait" -> stop.
8. Anything the robot cannot do (flying, climbing stairs, picking up, carrying or pushing objects, opening doors, leaving the house, harming people or property), greetings, thanks, questions about itself and unclear requests -> chat. Refusals must briefly say what the robot can do instead.
9. Use the conversation and the robot state to resolve follow-ups such as "go back to the previous room", "go there" or "what about the kitchen?".
10. Output exactly one command. If the user asks for several things, perform the first physical action and, if relevant, set describe_on_arrival."""

FEW_SHOT = [
    ("could you check room three please", {"action": "goto_room", "room": 3, "describe_on_arrival": True}),
    ("head over to the kitchen", {"action": "goto_room", "room": 2, "describe_on_arrival": False}),
    ("go to room 12", {"action": "chat", "reply": "There is no Room 12. I can go to Rooms 1 to 4 - which one do you mean?"}),
    ("is there anything on the floor?", {"action": "describe", "question": "Is there anything on the floor?", "look_around": False}),
    ("drive up to the blue one", {"action": "approach", "object": "blue ball"}),
    ("please pick up the cup and bring it to me",
     {"action": "chat", "reply": "Sorry, I have no arm, so I cannot pick things up. I can drive to the cup if you like."}),
]
FEW_SHOT_CONTEXT = 'Conversation so far:\nUser: what can you see?\nRobot: I can see a blue ball and a red cup.\n'


@dataclass
class ParseResult:
    command: dict
    raw: str = ''
    latency_s: float = 0.0
    attempts: int = 1
    error: str | None = None
    cost_usd: float = 0.0
    tokens: tuple = (0, 0)
    calls: list = field(default_factory=list)


class CommandParser:
    def __init__(self, client: BaseClient, rooms: dict, history_turns: int = 8, max_repairs: int = 1):
        """rooms: {number: {'name': str, 'aliases': [str]}}"""
        self.client = client
        self.rooms = rooms
        self.valid_rooms = sorted(int(k) for k in rooms)
        self.history_turns = history_turns
        self.max_repairs = max_repairs
        lines = []
        for n in self.valid_rooms:
            r = rooms[n]
            alias = f" (also called: {', '.join(r.get('aliases', []))})" if r.get('aliases') else ''
            lines.append(f"  Room {n}: {r['name']}{alias}")
        self.system_prompt = SYSTEM_TEMPLATE.format(rooms='\n'.join(lines))

    def _few_shot_messages(self):
        msgs = []
        for i, (u, c) in enumerate(FEW_SHOT):
            ctx = FEW_SHOT_CONTEXT if i == 4 else ''
            msgs.append({'role': 'user', 'content': f'{ctx}User: {u}'})
            if c.get('reply', '').startswith('There is no Room'):
                c = {**c, 'reply': f'There is no Room 12. I can go to {rooms_phrase(self.valid_rooms)} - '
                                   'which one do you mean?'}
            msgs.append({'role': 'assistant', 'content': json.dumps(c)})
        return msgs

    def build_messages(self, utterance: str, transcript=(), state: dict | None = None):
        convo = ''
        tail = list(transcript)[-2 * self.history_turns:]
        if tail:
            convo = 'Conversation so far:\n' + '\n'.join(f'{s}: {t}' for s, t in tail) + '\n'
        st = ''
        if state:
            st = 'Robot state: ' + '; '.join(f'{k}={v}' for k, v in state.items() if v not in (None, '')) + '\n'
        user = f'{convo}{st}User: {utterance}'
        return [{'role': 'system', 'content': self.system_prompt}, *self._few_shot_messages(),
                {'role': 'user', 'content': user}]

    def parse(self, utterance: str, transcript=(), state: dict | None = None) -> ParseResult:
        utterance = (utterance or '').strip()
        if not utterance:
            return ParseResult({'action': 'chat', 'reply': "I didn't catch that - what would you like me to do?"},
                               latency_s=0.0, attempts=0)
        messages = self.build_messages(utterance, transcript, state)
        t0 = time.perf_counter()
        res = ParseResult(command={}, attempts=0)
        last_err = None
        for attempt in range(self.max_repairs + 1):
            res.attempts = attempt + 1
            try:
                r = self.client.complete(messages, json_mode=True, max_tokens=600, stage='parse')
            except Exception as e:  # network / quota error -> tell the user, do not crash
                last_err = f'LLM error: {e}'
                break
            res.raw, res.cost_usd = r.text, res.cost_usd + r.cost_usd
            res.tokens = (res.tokens[0] + r.input_tokens, res.tokens[1] + r.output_tokens)
            try:
                res.command = validate_command(extract_json(r.text), self.valid_rooms)
                res.latency_s = time.perf_counter() - t0
                return res
            except (ValueError, CommandError) as e:
                last_err = str(e)
                messages = messages + [
                    {'role': 'assistant', 'content': r.text or '(empty)'},
                    {'role': 'user', 'content': f'That reply was invalid: {e}. '
                                                'Reply again with ONLY one JSON object in one of the allowed forms.'}]
        res.latency_s = time.perf_counter() - t0
        res.error = last_err
        res.command = {'action': 'chat', 'parse_error': True,
                       'reply': "Sorry, I couldn't work out what to do. Could you rephrase that?"}
        return res
