#!/usr/bin/env python3
"""Task 2.iv - evaluate the LLM command parser (Chen ZiHan).

No ROS needed; only API keys.   Example:
    python3 eval/eval_parser.py --profiles qwen_flash gemma4 deepseek_flash mistral_small --repeats 2
Outputs eval/results/parser_<time>.{csv,md}: accuracy per model and category,
latency, tokens and cost per call, and the list of failures for the analysis.
"""
import argparse
import os
import time

import yaml

from common import (EVAL_DIR, RESULTS, fmt_rate, mean, md_table, pct, rate, save_report, stamp,
                    write_csv)
from hri_robot.command_parser import CommandParser
from hri_robot.config import load_configs
from hri_robot.llm_client import CallLogger, make_client


def check(cmd, exp):
    if cmd.get('action') != exp['action']:
        return False, f"action {cmd.get('action')} != {exp['action']}"
    for k in ('room', 'describe_on_arrival', 'look_around'):
        if k in exp and cmd.get(k) != exp[k]:
            return False, f'{k}={cmd.get(k)} (expected {exp[k]})'
    if 'object_any' in exp and not any(w in cmd.get('object', '') for w in exp['object_any']):
        return False, f"object {cmd.get('object')!r} lacks {exp['object_any']}"
    if 'question' in exp:
        has_q = cmd.get('question') is not None
        if has_q != (exp['question'] == 'set'):
            return False, f"question={cmd.get('question')!r}"
    return True, ''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--profiles', nargs='+',
                    default=['qwen_flash', 'gemma4', 'deepseek_flash', 'mistral_small'])
    ap.add_argument('--repeats', type=int, default=1)
    ap.add_argument('--testset', default=os.path.join(EVAL_DIR, 'parser_testset.yaml'))
    ap.add_argument('--delay', type=float, default=0.0, help='seconds between calls (free-tier rate limits)')
    ap.add_argument('--mock', action='store_true', help='keyword stand-in instead of an LLM (tests this script only)')
    args = ap.parse_args()

    cfgs = load_configs()
    rooms = cfgs['rooms']['rooms']
    cases = yaml.safe_load(open(args.testset, encoding='utf-8'))['cases']
    ts = stamp()
    rows = []
    for prof in args.profiles:
        logger = CallLogger(os.path.join(RESULTS, f'parser_calls_{ts}.jsonl'))
        if args.mock:
            from hri_robot.mock_robot import make_mock_responder
            spec = {'provider': 'mock', 'model': 'keyword-baseline',
                    'responder': make_mock_responder(None, {k: v['name'] for k, v in rooms.items()})}
        else:
            spec = cfgs['models']['profiles'][prof]['parser']
        client = make_client(spec, logger, cfgs['models'].get('pricing'))
        parser = CommandParser(client, rooms)
        for rep in range(args.repeats):
            for c in cases:
                ctx = [tuple(t) for t in c.get('context', [])]
                state = {'current_room': None}
                r = parser.parse(c['text'], ctx, state)
                ok, why = check(r.command, c['expect'])
                rows.append({'model': client.model, 'profile': prof, 'rep': rep, 'id': c['id'], 'cat': c['cat'],
                             'text': c['text'], 'ok': ok, 'why': why, 'command': r.command, 'raw': r.raw,
                             'latency_s': round(r.latency_s, 3), 'attempts': r.attempts,
                             'in_tokens': r.tokens[0], 'out_tokens': r.tokens[1],
                             'cost_usd': r.cost_usd, 'error': r.error})
                print(f"[{prof}] {c['id']:3s} {'OK  ' if ok else 'FAIL'} {r.latency_s:5.2f}s  "
                      f"{c['text'][:45]:45s} -> {r.command.get('action')} {why}")
                if args.delay:
                    time.sleep(args.delay)
    write_csv(os.path.join(RESULTS, f'parser_{ts}.csv'), rows)

    cats = sorted({r['cat'] for r in rows})
    lines = [f'# Parser evaluation ({ts})', '',
             f'{len(cases)} utterances x {args.repeats} repeat(s); success = expected action and arguments.', '']
    table = []
    for prof in args.profiles:
        rs = [r for r in rows if r['profile'] == prof]
        table.append([rs[0]['model'], fmt_rate(rate(r['ok'] for r in rs)),
                      *(fmt_rate(rate(r['ok'] for r in rs if r['cat'] == c)) for c in cats),
                      f"{mean(r['latency_s'] for r in rs):.2f}", f"{pct([r['latency_s'] for r in rs], 90):.2f}",
                      f"{mean(r['in_tokens'] for r in rs):.0f}/{mean(r['out_tokens'] for r in rs):.0f}",
                      f"{1000 * mean(r['cost_usd'] for r in rs):.4f}",
                      sum(r['attempts'] > 1 for r in rs)])
    lines.append(md_table(['model', 'overall', *cats, 'mean lat. [s]', 'p90 lat. [s]', 'tokens in/out',
                           'cost / 1k calls [USD]', 'repairs'], table))
    lines += ['', '## Failures', '']
    fails = [r for r in rows if not r['ok']]
    lines.append(md_table(['model', 'id', 'utterance', 'got', 'reason'],
                          [[r['model'], r['id'], r['text'], r['command'], r['why']] for r in fails])
                 if fails else 'none')
    save_report(f'parser_{ts}.md', '\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
