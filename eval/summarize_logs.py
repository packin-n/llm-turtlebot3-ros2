#!/usr/bin/env python3
"""Summarise dialogue-manager logs (latency per stage, calls and cost per model).

Contribution: Chen ZiHan and Qiu Yuxin (joint) - Task 5.ii.
    python3 eval/summarize_logs.py logs/            # directory with calls.jsonl / turns.jsonl
"""
import argparse
import collections
import json
import os

from common import mean, md_table, pct, save_report, stamp


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('log_dir', nargs='?', default='logs')
    args = ap.parse_args()
    calls = [c for c in read_jsonl(os.path.join(args.log_dir, 'calls.jsonl')) if 'error' not in c]
    errors = [c for c in read_jsonl(os.path.join(args.log_dir, 'calls.jsonl')) if 'error' in c]
    turns = read_jsonl(os.path.join(args.log_dir, 'turns.jsonl'))

    by = collections.defaultdict(list)
    for c in calls:
        by[(c.get('model'), c.get('stage'))].append(c)
    rows = [[m, s, len(v), f"{mean(x['latency_s'] for x in v):.2f}", f"{pct([x['latency_s'] for x in v], 90):.2f}",
             f"{mean(x.get('input_tokens', 0) for x in v):.0f}", f"{mean(x.get('output_tokens', 0) for x in v):.0f}",
             f"{sum(x.get('cost_usd', 0) for x in v):.4f}"] for (m, s), v in sorted(by.items(), key=str)]
    stages = collections.defaultdict(list)
    outcome = collections.defaultdict(list)
    for t in turns:
        for k, v in t.get('stages', {}).items():
            if isinstance(v, dict) and 'latency_s' in v:
                stages[k].append(v['latency_s'])
                outcome[k].append(bool(v.get('ok')))
    srows = [[k, len(v), f'{sum(outcome[k])}/{len(outcome[k])}', f'{mean(v):.2f}', f'{pct(v, 50):.2f}',
              f'{pct(v, 90):.2f}'] for k, v in sorted(stages.items())]
    text = '\n'.join([
        f'# Log summary: {args.log_dir}', '',
        f'{len(turns)} turns, {len(calls)} successful model calls, {len(errors)} failed calls, '
        f"total list-price cost USD {sum(c.get('cost_usd', 0) for c in calls):.4f}", '',
        '## Stages', '', md_table(['stage', 'n', 'ok', 'mean [s]', 'median [s]', 'p90 [s]'], srows), '',
        '## Model calls', '',
        md_table(['model', 'stage', 'calls', 'mean lat. [s]', 'p90 lat. [s]', 'in tok', 'out tok', 'cost [USD]'], rows),
    ]) + '\n'
    save_report(f'logs_{stamp()}.md', text)


if __name__ == '__main__':
    main()
