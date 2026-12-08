"""Re-cut our cycles from the saved v3.7.0 predictions (deep/ours.pkl 'pred') and prepared.pkl, with a configurable
stride-time cap. Same rules as datasets_deep_20261124/scripts/ours.py except the cap. No retraining.
Usage: python3 -I ours_recut.py <cap_s> <out.pkl>"""
import pickle, sys
import numpy as np
from scipy.signal import find_peaks

CAP = float(sys.argv[1]); OUT = sys.argv[2]
S = pickle.load(open('/home/claude/work/v37/prepared.pkl', 'rb'))
pred = pickle.load(open('/home/claude/work/deep/ours.pkl', 'rb'))['pred']


def period(tt, y, p0, p1):
    m = (tt >= p0) & (tt <= p1) & np.isfinite(y)
    if m.sum() < 30: return np.nan
    t = tt[m]; dt = np.median(np.diff(t)); u = np.arange(t[0], t[-1], dt); v = np.interp(u, t, y[m]); v = v - v.mean()
    ac = np.correlate(v, v, 'full')[len(v) - 1:]; ac /= ac[0]
    lo, hi = int(0.7 / dt), min(len(ac) - 1, int((CAP + 0.1) / dt))
    if hi <= lo: return np.nan
    k = lo + int(np.argmax(ac[lo:hi])); return k * dt if ac[k] > 0.3 else np.nan


def cycles(tt, y, p0, p1, Tp=None, fs_min=8):
    m = (tt >= p0) & (tt <= p1) & np.isfinite(y)
    t, v = tt[m], y[m]
    if len(t) < 10: return []
    dt = np.median(np.diff(t))
    thr = max(15.0, 0.6 * np.percentile(v, 95))
    pk, _ = find_peaks(v, height=thr, distance=max(1, int(0.7 / dt)), prominence=10)
    out = []
    for a_, b_ in zip(pk[:-1], pk[1:]):
        T_ = t[b_] - t[a_]
        if 0.7 <= T_ <= CAP and (b_ - a_) >= fs_min * T_ * 0.5 and (Tp is None or not np.isfinite(Tp) or abs(T_ - Tp) <= 0.25 * Tp):
            out.append((np.interp(np.linspace(t[a_], t[b_], 101), t, v), T_))
    return out


rows = []
for name, s in S.items():
    for i, (p0, p1, d) in enumerate(s['passes']):
        j = s['near'][i]
        Tp = period(s['t'], s['F'][:, j], p0, p1)
        rc = cycles(s['t'], s['F'][:, j], p0, p1, Tp=Tp)
        mc = cycles(s['tr'], pred[name][:, j], p0, p1, Tp=Tp)
        refpk = np.median([c.max() for c, _ in rc]) if rc else np.nan
        rows.append(dict(walk=name, pass_=i, leg='LR'[j], ref_cycles=rc, model_cycles=mc, ref_peak=refpk, period=Tp,
                         p0=float(p0), p1=float(p1)))
pickle.dump(dict(rows=rows, cap=CAP), open(OUT, 'wb'))
nl = lambda r: 40 <= r['ref_peak'] <= 75
for lab, sel in (('normal', nl), ('stiff', lambda r: r['ref_peak'] < 35)):
    R = [r for r in rows if sel(r)]
    Ts = [T_ for r in R for _, T_ in r['ref_cycles']]
    print('cap', CAP, lab, 'passes', len(R), 'ref cycles', len(Ts), 'L', sum(len(r['model_cycles']) for r in R if r['leg'] == 'L'),
          'R', sum(len(r['model_cycles']) for r in R if r['leg'] == 'R'), 'stride median %.2f, max %.2f' % (np.median(Ts), max(Ts)))
