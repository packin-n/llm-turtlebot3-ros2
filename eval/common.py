"""Shared helpers for the evaluation scripts (path setup, stats, tables).

Contribution: Chen ZiHan and Qiu Yuxin (joint).
"""
import csv
import os
import statistics
import sys
import time

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
PKG_DIR = os.path.join(os.path.dirname(EVAL_DIR), 'ros2_ws', 'src', 'hri_robot')
RESULTS = os.path.join(EVAL_DIR, 'results')
if PKG_DIR not in sys.path:
    sys.path.insert(0, PKG_DIR)
os.makedirs(RESULTS, exist_ok=True)


def stamp():
    return time.strftime('%Y%m%d_%H%M%S')


def mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.mean(xs) if xs else float('nan')


def pct(xs, q):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return float('nan')
    k = min(len(xs) - 1, max(0, round(q / 100 * (len(xs) - 1))))
    return xs[k]


def rate(bools):
    bools = [b for b in bools if b is not None]
    return (sum(bool(b) for b in bools), len(bools))


def fmt_rate(r):
    k, n = r
    return f'{k}/{n} ({100 * k / n:.0f}%)' if n else 'n/a'


def md_table(header, rows):
    out = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    out += ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]
    return '\n'.join(out)


def write_csv(path, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    for r in rows[1:]:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def save_report(name, text):
    path = os.path.join(RESULTS, name)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(text)
    print(text)
    print(f'\n-> saved {path}')
    return path
