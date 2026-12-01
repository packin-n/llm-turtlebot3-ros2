#!/usr/bin/env python3
"""Task 3.iii - compare VLM services on the captured scenes (Chen ZiHan and Qiu Yuxin).

No ROS needed (runs on the saved images).  Example:
    python3 eval/eval_vlm.py --profiles qwen_flash gemma4 mistral_small
For each scene and model: one description call (same prompt as the robot)
and one VQA call.  Objects are scored automatically with keyword matching:
  correct       ground-truth object mentioned
  missed        ground-truth object not mentioned
  hallucinated  a house object (or common distractor) mentioned but not visible
Automatic scores are a first pass - the CSV has empty columns for manual
correction, which the report should use for the final table.
"""
import argparse
import glob
import json
import os
import re
import time

from common import EVAL_DIR, RESULTS, fmt_rate, mean, md_table, pct, rate, save_report, stamp, write_csv
from hri_robot import world_layout as W
from hri_robot.config import load_configs
from hri_robot.llm_client import CallLogger, make_client
from hri_robot.scene_describer import DESCRIBE_SYSTEM, VQA_SYSTEM

# words -> object key; house objects use their synonyms, plus common distractors
VOCAB = {t.name: sorted(set(t.synonyms + [t.label.split()[-1]])) for t in W.THINGS}
DISTRACTORS = {'sink': ['sink'], 'toilet': ['toilet'], 'computer': ['computer', 'laptop'],
               'person': ['person', 'man', 'woman', 'people'], 'animal': ['dog', 'cat'],
               'bottle': ['bottle'], 'window': ['window'], 'painting': ['painting', 'picture frame']}


def mentioned(text, words):
    t = text.lower()
    return any(re.search(r'\b' + re.escape(w) + r's?\b', t) for w in words)


def expect_words(words):
    """YAML 1.1 reads an unquoted yes/no as a bool (also in scenes captured before the quoting fix)."""
    return [('yes' if w else 'no') if isinstance(w, bool) else str(w) for w in words]


def score(text, visible_names):
    vis = set(visible_names)
    correct = [n for n in vis if mentioned(text, VOCAB[n])]
    missed = [n for n in vis if n not in correct]
    # synonyms shared by several things (e.g. 'table' for coffee table and bedside table)
    covered = set()
    for n in correct:
        covered |= set(VOCAB[n])
    halluc = []
    for n, words in VOCAB.items():
        if n in vis:
            continue
        if mentioned(text, [w for w in words if w not in covered]):
            halluc.append(n)
    halluc += [k for k, words in DISTRACTORS.items() if mentioned(text, words)]
    return correct, missed, halluc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--profiles', nargs='+',
                    default=['qwen_flash', 'gemma4', 'mistral_small'])
    ap.add_argument('--scenes', default=os.path.join(EVAL_DIR, 'scenes'))
    ap.add_argument('--delay', type=float, default=0.0)
    ap.add_argument('--targets-only', action='store_true', help='score small objects only (ignore furniture)')
    args = ap.parse_args()
    import cv2
    cfgs = load_configs()
    files = sorted(glob.glob(os.path.join(args.scenes, 'S*.json')))
    if not files:
        raise SystemExit('no scenes found - run capture_scenes.py first')
    ts = stamp()
    rows = []
    for prof in args.profiles:
        logger = CallLogger(os.path.join(RESULTS, f'vlm_calls_{ts}.jsonl'))
        client = make_client(cfgs['models']['profiles'][prof]['vlm'], logger, cfgs['models'].get('pricing'))
        for f in files:
            sc = json.load(open(f, encoding='utf-8'))
            img = cv2.imread(f[:-5] + '.png')
            vis = [v['name'] for v in sc['visible']
                   if not args.targets_only or W.THINGS_BY_NAME[v['name']].target]
            row = {'model': client.model, 'profile': prof, 'scene': sc['id'], 'visible': vis}
            try:
                r = client.complete([{'role': 'system', 'content': DESCRIBE_SYSTEM},
                                     {'role': 'user', 'content': 'Describe what you can see.'}],
                                    images=[('Image 1 (straight ahead):', img)], max_tokens=400, stage='describe')
                c, m, h = score(r.text, vis)
                row.update(description=r.text, desc_latency_s=round(r.latency_s, 2), desc_cost_usd=r.cost_usd,
                           desc_tokens=f'{r.input_tokens}/{r.output_tokens}', correct=c, missed=m,
                           hallucinated=h, n_correct=len(c), n_missed=len(m), n_halluc=len(h))
                q = client.complete([{'role': 'system', 'content': VQA_SYSTEM},
                                     {'role': 'user', 'content': f"Question: {sc['question']}"}],
                                    images=[('Image 1 (straight ahead):', img)], max_tokens=200, stage='vqa')
                row.update(question=sc['question'], answer=q.text, vqa_ok=mentioned(q.text, expect_words(sc['vqa_expect'])),
                           vqa_latency_s=round(q.latency_s, 2), vqa_cost_usd=q.cost_usd)
            except Exception as e:  # noqa: BLE001
                row.update(error=str(e))
            row.update(manual_correct='', manual_missed='', manual_halluc='', manual_vqa_ok='')
            rows.append(row)
            print(f"[{prof}] {sc['id']}: +{row.get('n_correct')} -{row.get('n_missed')} "
                  f"!{row.get('n_halluc')}  {row.get('description', row.get('error', ''))[:90]!r}")
            if args.delay:
                time.sleep(args.delay)
    write_csv(os.path.join(RESULTS, f'vlm_{ts}.csv'), rows)

    table = []
    for prof in args.profiles:
        rs = [r for r in rows if r['profile'] == prof and 'error' not in r]
        if not rs:
            continue
        nc, nm, nh = (sum(r[k] for r in rs) for k in ('n_correct', 'n_missed', 'n_halluc'))
        lat = [r['desc_latency_s'] for r in rs]
        cost = mean(r['desc_cost_usd'] for r in rs)
        table.append([rs[0]['model'], len(rs), nc, nm, nh,
                      f'{100 * nc / max(1, nc + nm):.0f}%', f'{100 * nc / max(1, nc + nh):.0f}%',
                      fmt_rate(rate(r['vqa_ok'] for r in rs)),
                      f'{mean(lat):.2f} / {pct(lat, 90):.2f}', f'{cost * 1000:.3f}',
                      sum('error' in r for r in rows if r['profile'] == prof)])
    lines = [f'# VLM comparison ({ts})', '',
             f'{len(files)} scenes; automatic keyword scoring (verify manually with the CSV).', '',
             md_table(['model', 'scenes', 'correct', 'missed', 'hallucinated', 'recall', 'precision',
                       'VQA correct', 'desc. latency mean/p90 [s]', 'cost / 1k desc. [USD]', 'errors'], table),
             '', '## Per scene', '',
             md_table(['scene', 'model', 'visible (GT)', 'description', 'missed', 'halluc.', 'VQA', 'answer'],
                      [[r['scene'], r['model'], ', '.join(r['visible']),
                        r.get('description', r.get('error', '')).replace('\n', ' '),
                        ', '.join(r.get('missed', [])), ', '.join(r.get('hallucinated', [])),
                        'ok' if r.get('vqa_ok') else 'x', r.get('answer', '').replace('\n', ' ')] for r in rows])]
    save_report(f'vlm_{ts}.md', '\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
