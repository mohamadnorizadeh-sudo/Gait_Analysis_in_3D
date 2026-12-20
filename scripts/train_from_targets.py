#!/usr/bin/env python3
"""v3.10.0: train the knee-angle model from per-frame target files (several people, one recording each).

A target file belongs to one recording and holds, for every frame of its keypoints.jsonl, the reference knee angle
to learn (empty = do not train on this frame). It is made off the walker by aligning a reference system with the
recording (validation/gait_lab_20261215: the gait lab's markerless angles, walking strides only). Format:

    # session=side_session_20261215_092239_001_First_test
    t,target_L,target_R
    2125.6018,,
    2125.9588,12.3,10.9

Training itself runs on the walker, so the saved model matches the scikit-learn version installed there.

    python3 scripts/train_from_targets.py --targets DIR --runs ~/gait_v2/runs --out config/angle_model_9p.pkl \
        --label "trained with 9 persons"
"""
import argparse
import glob
import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gait3d.angle_model import OWN_FEATURE_VERSION, AngleModel, leg_features, valid  # noqa: E402
from train_angle_model import fit, load_session, predict  # noqa: E402


def read_targets(path):
    session = None
    for line in open(path):
        if line.startswith('#') and 'session=' in line:
            session = line.split('session=')[1].strip()
            break
    a = np.genfromtxt(path, delimiter=',', names=True, skip_header=1)
    return session, a['t'], np.column_stack([a['target_L'], a['target_R']])


def load(path, runs):
    session, t, Y = read_targets(path)
    hits = glob.glob(os.path.join(runs, '**', session), recursive=True) if session else []
    if not hits:
        sys.exit('%s: recording %r not found under %s' % (path, session, runs))
    tp, P = load_session(hits[0])
    if len(tp) != len(t) or np.max(np.abs(tp - t)) > 1e-3:
        sys.exit('%s: frames do not match %s (%d vs %d rows)' % (path, hits[0], len(t), len(tp)))
    V = valid(P)
    Y = Y.copy()
    Y[~V] = np.nan                      # a frame where a camera misses the leg gives no live value: do not train on it
    return dict(name=session, Xs=leg_features(P, OWN_FEATURE_VERSION), V=V, Y=Y)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--targets', required=True, help='folder with *_targets.csv')
    ap.add_argument('--runs', default='runs', help='folder that holds the recordings (searched recursively)')
    ap.add_argument('--out', default='config/angle_model_9p.pkl')
    ap.add_argument('--label', default='')
    ap.add_argument('--no-cv', action='store_true', help='skip the leave-one-recording-out check')
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.targets, '*_targets.csv')))
    if len(files) < 2:
        sys.exit('need at least two target files in %s' % a.targets)
    S = [load(f, a.runs) for f in files]
    for s in S:
        print('%s: %d frames, training frames L %d / R %d' % (s['name'], len(s['Y']), (~np.isnan(s['Y'][:, 0])).sum(),
                                                             (~np.isnan(s['Y'][:, 1])).sum()))
    stack = lambda ss: ([np.vstack([q['Xs'][j] for q in ss]) for j in range(2)], np.vstack([q['Y'] for q in ss]))
    if not a.no_cv:
        print('leave one recording out, frame RMSE on the training frames (deg):')
        E = [[], []]
        for i, s in enumerate(S):
            pred = predict(fit(*stack([q for k, q in enumerate(S) if k != i]), 'gbm', OWN_FEATURE_VERSION), s['Xs'], s['V'])
            e = pred - s['Y']
            print('  %s  L %.1f  R %.1f' % (s['name'], *[np.sqrt(np.nanmean(e[:, j] ** 2)) for j in range(2)]))
            for j in range(2):
                E[j].append(e[~np.isnan(e[:, j]), j])
        print('  pooled  L %.1f  R %.1f' % tuple(np.sqrt(np.mean(np.concatenate(E[j]) ** 2)) for j in range(2)))
    Xa, Ya = stack(S)
    gbm, ridge = fit(Xa, Ya, 'gbm', OWN_FEATURE_VERSION), fit(Xa, Ya, 'ridge', OWN_FEATURE_VERSION)
    rj = {'coef': [m.coef_.tolist() for m in ridge], 'intercept': [float(m.intercept_) for m in ridge]}
    meta = {'label': a.label, 'trained_from': 'targets', 'sessions': [s['name'] for s in S]}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'wb') as fh:
        pickle.dump({'feature_version': OWN_FEATURE_VERSION, 'gbm': gbm, 'ridge': rj, **meta}, fh)
    with open(a.out.replace('.pkl', '_ridge.json'), 'w') as fh:
        json.dump({'feature_version': OWN_FEATURE_VERSION, **rj, **meta}, fh)
    m = AngleModel(a.out)
    print('saved %s and its ridge copy: %s model, feature version %d, %d recordings, %d / %d training frames (L / R)%s' % (
        a.out, m.kind, m.version, len(S), (~np.isnan(Ya[:, 0])).sum(), (~np.isnan(Ya[:, 1])).sum(),
        ', label "%s"' % a.label if a.label else ''))


if __name__ == '__main__':
    main()
