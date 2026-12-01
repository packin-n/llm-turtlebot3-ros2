# Parser evaluation (20260917_155124)

32 utterances x 1 repeat(s); success = expected action and arguments.

| model | overall | canonical | chat | find_room | follow_up | invalid | paraphrase | visual_question | mean lat. [s] | p90 lat. [s] | tokens in/out | cost / 1k calls [USD] | repairs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| keyword-baseline | 18/32 (56%) | 6/6 (100%) | 1/2 (50%) | 0/2 (0%) | 0/5 (0%) | 5/7 (71%) | 3/7 (43%) | 3/3 (100%) | 0.00 | 0.00 | 946/18 | 0.0000 | 0 |

## Failures

| model | id | utterance | got | reason |
|---|---|---|---|---|
| keyword-baseline | P3 | Take me to the kitchen | {'action': 'chat', 'reply': 'I can go to a room, describe what I see or move to an object.'} | action chat != goto_room |
| keyword-baseline | P5 | can u drive over to room number four and tell me what's there | {'action': 'chat', 'reply': 'I can go to a room, describe what I see or move to an object.'} | action chat != goto_room |
| keyword-baseline | P6 | roll up next to that red ball | {'action': 'chat', 'reply': 'I can go to a room, describe what I see or move to an object.'} | action chat != approach |
| keyword-baseline | P7 | have a good look around this room | {'action': 'chat', 'reply': 'I can go to a room, describe what I see or move to an object.'} | action chat != describe |
| keyword-baseline | I2 | Go to room zero | {'action': 'approach', 'object': 'room zero'} | action approach != chat |
| keyword-baseline | I5 | go to the garage | {'action': 'approach', 'object': 'garage'} | action approach != chat |
| keyword-baseline | H1 | hello, who are you? | {'action': 'describe', 'question': 'hello, who are you?', 'look_around': False} | action describe != chat |
| keyword-baseline | F1 | go to the room with a bed | {'action': 'approach', 'object': 'room with a bed'} | action approach != find_room |
| keyword-baseline | F2 | find the room that has a sofa in it | {'action': 'chat', 'reply': 'I can go to a room, describe what I see or move to an object.'} | action chat != find_room |
| keyword-baseline | M1 | move to it | {'action': 'approach', 'object': 'it'} | object 'it' lacks ['mug', 'cup', 'table'] |
| keyword-baseline | M2 | go back to the previous room | {'action': 'chat', 'reply': 'I can go to a room, describe what I see or move to an object.'} | action chat != goto_room |
| keyword-baseline | M3 | drive to the round thing | {'action': 'approach', 'object': 'round thing'} | object 'round thing' lacks ['ball'] |
| keyword-baseline | M4 | and now the next one | {'action': 'chat', 'reply': 'I can go to a room, describe what I see or move to an object.'} | action chat != goto_room |
| keyword-baseline | M5 | sorry, I meant four | {'action': 'chat', 'reply': 'I can go to a room, describe what I see or move to an object.'} | action chat != goto_room |
