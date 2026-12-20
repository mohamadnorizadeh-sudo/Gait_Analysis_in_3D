#!/usr/bin/env python3
"""v3.10.1: unpack a compact target bundle into the *_targets.csv files that train_from_targets.py reads.

The bundle is JSON {recording name: [L values, R values]}, one value per frame of that recording's keypoints.jsonl,
in half degrees (null = do not train on this frame); the frame times are taken from the recording itself.

    python3 scripts/targets_unpack.py bundle.json --runs ~/gait_v2/runs --out targets_dir
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_angle_model import load_session  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('bundle')
    ap.add_argument('--runs', default='runs')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for name, (L, R) in sorted(json.load(open(a.bundle)).items()):
        hits = glob.glob(os.path.join(a.runs, '**', name), recursive=True)
        if not hits:
            sys.exit('recording %s not found under %s' % (name, a.runs))
        t, _ = load_session(hits[0])
        if not len(t) == len(L) == len(R):
            sys.exit('%s: %d frames in the recording, %d / %d values in the bundle' % (name, len(t), len(L), len(R)))
        f = lambda v: '' if v is None else '%.1f' % (v / 2)
        with open(os.path.join(a.out, name + '_targets.csv'), 'w') as fh:
            fh.write('# session=%s\nt,target_L,target_R\n' % name)
            for ti, l, r in zip(t, L, R):
                fh.write('%.4f,%s,%s\n' % (ti, f(l), f(r)))
        print('%s: %d frames, %d / %d training values (L / R)' % (name, len(t), sum(v is not None for v in L),
                                                                 sum(v is not None for v in R)))


if __name__ == '__main__':
    main()
