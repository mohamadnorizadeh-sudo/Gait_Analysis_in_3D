"""Review fix (8 Dec 2026): re-checks and corrects the dataset comparison of v3.7.1-v3.7.3.

Reads (unchanged): /home/claude/work/deep/norms.pkl, /home/claude/work/newds/raw_curves.pkl,
/home/claude/work/norm/fukuchi/*ang.txt, and our cycles re-cut by ours_recut.py into /home/claude/work/fix/ours_cap25.pkl
(identical to the old deep/ours.pkl) and ours_cap35.pkl (stride cap 3.5 s, as train_angle_model.py documents).
Writes /home/claude/work/fix/results.json and /home/claude/work/fix/fig/*.png.
Run: cd /tmp && python3 -I <this file>
"""
import glob, json, os, pickle
import numpy as np, pandas as pd
from scipy.optimize import minimize
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

D, NW, F = '/home/claude/work/deep', '/home/claude/work/newds', '/home/claude/work/fix'
os.makedirs(f'{F}/fig', exist_ok=True)
NORM = pickle.load(open(f'{D}/norms.pkl', 'rb'))
RAW = pickle.load(open(f'{NW}/raw_curves.pkl', 'rb'))
OLD_EXT = json.load(open(f'{NW}/results_ext.json'))
OLD_DEEP = json.load(open(f'{D}/results.json'))
SETS = {k: pickle.load(open(f'{F}/ours_{k}.pkl', 'rb'))['rows'] for k in ('cap25', 'cap35')}
SER = ('ipad', 'piL', 'piR')
NAME = {'ipad': 'iPad', 'piL': 'Pi left', 'piR': 'Pi right'}
COL = {'ipad': '#2a78d6', 'piL': '#eb6834', 'piR': '#1baf7a'}
GREY, PLUM = '#8a8f98', '#9b3f8f'
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 150})
rmse = lambda a, b: float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))
r1 = lambda v: None if v is None else round(float(v), 1)


def auc(a, b):  # P(a > b)
    a, b = np.asarray(a, float)[:, None], np.asarray(b, float)[None, :]
    return float(np.mean(a > b) + 0.5 * np.mean(a == b))


def rot(c):  # same as analyse_ext.py: start at the swing peak searched in 45-95 % of a heel-strike cycle
    c = np.asarray(c, float)[:100]; k = 45 + int(np.argmax(c[45:95])); r = np.r_[c[k:], c[:k]]; return np.r_[r, r[0]]


# ---------------- feature definitions ----------------
# Healthy / stroke curves are periodic and rotated to start at their single swing peak: the window 0-15 + 86-100 %
# holds ONE peak. Our cycles run from one detected swing peak to the NEXT one, so the same window holds TWO different
# peaks and its maximum is the larger of the two (old rule). Fair rule for ours: the opening peak only (0-15 %), so each
# detected swing peak is used once per stride, exactly like one peak per healthy curve.
def peak_ref(C): return np.atleast_2d(C)[:, np.r_[0:15, 86:101]].max(1)
def peak_ours_old(C): return np.atleast_2d(C)[:, np.r_[0:15, 86:101]].max(1)
def peak_ours_fair(C): return np.atleast_2d(C)[:, 0:15].max(1)
def stance(C): return np.atleast_2d(C)[:, 20:80].min(1)


# ---------------- references ----------------
REF = {}
for key, v in NORM.items():
    if v.get('subjects') is not None:
        S = np.array([rot(c) for c in v['subjects']]); REF[key] = dict(v, S=S, m=S.mean(0), sd=S.std(0, ddof=1))
    else:
        k = 45 + int(np.argmax(v['mean'][45:95])); sd = np.asarray(v['sd'])[:100]; sd = np.r_[sd[k:], sd[:k]]
        REF[key] = dict(v, S=None, m=rot(v['mean']), sd=np.r_[sd, sd[0]])
VA = np.array([rot(c) for c in RAW['vc_able'].values()])
REF['VC able'] = dict(dataset='Van Criekinge 2023', speed=None, S=VA, m=VA.mean(0), sd=VA.std(0, ddof=1), n=len(VA))
L = pd.DataFrame([{k: v for k, v in r.items() if k != 'knee'} for r in RAW['len']])
LK = np.array([rot(r['knee']) for r in RAW['len']])
BINS = [(0.25, 0.8, 'Lencioni <0.8'), (0.8, 1.0, 'Lencioni 0.8-1.0'), (1.0, 1.2, 'Lencioni 1.0-1.2'), (1.2, 1.4, 'Lencioni 1.2-1.4'),
        (1.4, 2.4, 'Lencioni >1.4')]
LEN_SUBJ = []
for lo, hi, key in BINS:
    S, sp = [], []
    for sid, g in L[(L.age >= 18) & (L.speed >= lo) & (L.speed < hi)].groupby('subject'):
        c = LK[g.index].mean(0); S.append(c); sp.append(g.speed.mean())
        LEN_SUBJ.append(dict(subject=sid, bin=key, speed=g.speed.mean(), n_trials=len(g), curve=c,
                             mean_trial_peak=float(peak_ref(LK[g.index]).mean()),
                             peak_of_hs_mean=float(np.max(np.mean([RAW['len'][i]['knee'] for i in g.index], 0)))))
    S = np.array(S); REF[key] = dict(dataset='Lencioni 2019', speed=float(np.mean(sp)), S=S, m=S.mean(0), sd=S.std(0, ddof=1), n=len(S))
P_lab = np.array([rot(RAW['vc_stroke_P'][k]) for k in sorted(RAW['vc_stroke_P'])])
N_lab = np.array([rot(RAW['vc_stroke_N'][k]) for k in sorted(RAW['vc_stroke_N'])])
pP, pN = peak_ref(P_lab), peak_ref(N_lab)
p_more, p_less = np.minimum(pP, pN), np.maximum(pP, pN)
hp = peak_ref(VA)
fuk_d = []  # signed R-L swing-peak difference of healthy adults, Fukuchi overground slow
for f in sorted(glob.glob('/home/claude/work/norm/fukuchi/WBDS*walkOSang.txt')):
    a = pd.read_csv(f, sep='\t')
    if np.isfinite(a['RKneeAngleZ']).all() and np.isfinite(a['LKneeAngleZ']).all():
        fuk_d.append(a['RKneeAngleZ'].max() - a['LKneeAngleZ'].max())
fuk_d = np.array(fuk_d)

RES = {'notes': {}}
rng = np.random.default_rng(20261208)

# ---------------- averaging artefact (sensitivity): healthy person curves are stride averages ----------------
LS = pd.DataFrame([{k: v for k, v in d.items() if k != 'curve'} for d in LEN_SUBJ])
LS['peak_of_mean'] = [float(peak_ref(d['curve'])[0]) for d in LEN_SUBJ]
LS['stance'] = [float(stance(d['curve'])[0]) for d in LEN_SUBJ]
multi = LS[LS.n_trials >= 3]
RES['averaging_artefact_lencioni'] = dict(n_subject_bins=int(len(multi)),
                                          mean_trial_peak_minus_peak_of_heelstrike_aligned_mean=float((multi.mean_trial_peak - multi.peak_of_hs_mean).mean()))


# ---------------- our cycles, per set ----------------
def our_sets(rows):
    normal = lambda r: 40 <= r['ref_peak'] <= 75
    stiffp = lambda r: r['ref_peak'] < 35
    out = {}
    for cls, sel in (('normal', normal), ('stiff', stiffp)):
        d = {}
        for s in SER:
            cyc, keys = [], []
            for r in rows:
                if not (np.isfinite(r['ref_peak']) and sel(r)): continue
                src = r['ref_cycles'] if s == 'ipad' else (r['model_cycles'] if r['leg'] == s[-1] else [])
                for c, _ in src: cyc.append(c); keys.append(f"{r['walk']}:{r['pass_']}")
            d[s] = (np.array(cyc).reshape(-1, 101), np.array(keys))
        out[cls] = d
    return out


def pass_vals(C, keys, fn):
    u = list(dict.fromkeys(keys)); v = fn(C)
    return np.array([v[keys == p].mean() for p in u]), u


def mixed_fit(x, y, g):
    """Random-intercept linear model y = b0 + b1 x + u_g + e by ML (scipy). Returns beta, cov(beta), var_u, var_e."""
    X = np.c_[np.ones(len(x)), x]; groups = [np.where(g == k)[0] for k in np.unique(g)]
    def parts(th):
        vu, ve = np.exp(th); XtVX = np.zeros((2, 2)); XtVy = np.zeros(2); ld = 0.0
        for ix in groups:
            n = len(ix); Vi = ve * np.eye(n) + vu; Vinv = np.linalg.inv(Vi); Xi, yi = X[ix], y[ix]
            XtVX += Xi.T @ Vinv @ Xi; XtVy += Xi.T @ Vinv @ yi; ld += np.linalg.slogdet(Vi)[1]
        return XtVX, XtVy, ld
    def nll(th):
        XtVX, XtVy, ld = parts(th); b = np.linalg.solve(XtVX, XtVy); vu, ve = np.exp(th); q = 0.0
        for ix in groups:
            r_ = y[ix] - X[ix] @ b; q += r_ @ np.linalg.inv(ve * np.eye(len(ix)) + vu) @ r_
        return 0.5 * (ld + q)
    th = minimize(nll, np.log([np.var(y) / 2, np.var(y) / 2]), method='Nelder-Mead', options=dict(xatol=1e-6, fatol=1e-8, maxiter=4000)).x
    XtVX, XtVy, _ = parts(th); b = np.linalg.solve(XtVX, XtVy)
    return b, np.linalg.inv(XtVX), float(np.exp(th[0])), float(np.exp(th[1]))


def speed_from_stride(stride):
    ms = sorted([(v['speed'], v['stride']) for k, v in NORM.items() if k.startswith('Moreira')])
    v_m = float(np.interp(-stride, [-s for _, s in ms], [sp for sp, _ in ms]))
    A = L[L.age >= 18]; st = 120.0 / A.cadence.values  # cadence in steps/min -> stride time
    ok = np.isfinite(st) & (st > 0.6) & (st < 4.5)
    co = np.polyfit(np.log(st[ok]), np.log(A.speed.values[ok]), 1); v_l = float(np.exp(np.polyval(co, np.log(stride))))
    return v_m, v_l, float(st[ok].max())


def analyse(set_name):
    rows = SETS[set_name]; O = our_sets(rows); R = {}
    ON, OS = O['normal'], O['stiff']
    stride = float(np.median([T_ for r in rows if np.isfinite(r['ref_peak']) and 40 <= r['ref_peak'] <= 75 for _, T_ in r['ref_cycles']]))
    v_m, v_l, lmax = speed_from_stride(stride)
    R['stride_s'] = stride; R['speed_moreira_rel'] = v_m; R['speed_lencioni_rel'] = v_l; R['lencioni_max_stride_s'] = lmax
    our_speed = v_m
    R['counts'] = {cls: {s: dict(cycles=int(len(O[cls][s][0])), passes=int(len(set(O[cls][s][1])))) for s in SER} for cls in O}

    # ---- F1: swing-peak feature, old vs fair ----
    R['F1_peak'] = {s: dict(old=float(peak_ours_old(ON[s][0]).mean()), fair_opening=float(peak_ours_fair(ON[s][0]).mean()),
                            mean_of_two=float(((ON[s][0][:, 0] + ON[s][0][:, 100]) / 2).mean()),
                            pass_level_fair=float(pass_vals(*ON[s], peak_ours_fair)[0].mean()),
                            stance=float(stance(ON[s][0]).mean())) for s in SER}

    # ---- curve gap to key references, percentile among healthy people ----
    OM = {s: ON[s][0].mean(0) for s in SER}
    keys = ['Moreira 0.42', 'Moreira 0.56', 'Fukuchi T01 All', 'Lencioni <0.8', 'VC able']
    R['rmse'] = {s: {k: rmse(OM[s], REF[k]['m']) for k in keys} for s in SER}
    pct = {}
    for k in ('Moreira 0.56', 'Fukuchi T01 All', 'Lencioni <0.8', 'VC able'):
        S = REF[k]['S']; b1 = np.array([rmse(S[i], np.delete(S, i, 0).mean(0)) for i in range(len(S))])
        pct[k] = {s: float(np.mean(b1 <= R['rmse'][s][k]) * 100) for s in SER}
    R['percentile_among_healthy'] = pct
    allc = [k for k in REF if REF[k].get('S') is not None or REF[k]['dataset'] in ('Schwartz 2008', 'Pinzone 2014')]
    allc = [k for k in allc if ('Older' not in k and 'Young' not in k and 'braced' not in k)]
    gaps = {s: sorted(((rmse(OM[s], REF[k]['m']), k) for k in allc), reverse=True) for s in SER}
    R['furthest_condition'] = {s: [(k, round(v, 1)) for v, k in gaps[s][:3]] for s in SER}

    # ---- F3: lab-to-lab, speed-matched ----
    known = [k for k in REF if (k.startswith('Moreira') or (k.startswith('Fukuchi') and k.endswith(' All')) or k.startswith('Lencioni'))]
    pairs = []
    for i, a in enumerate(known):
        for b in known[i + 1:]:
            if REF[a]['dataset'] != REF[b]['dataset'] and abs(REF[a]['speed'] - REF[b]['speed']) <= 0.15:
                pairs.append((a, b, REF[a]['speed'], REF[b]['speed'], rmse(REF[a]['m'], REF[b]['m'])))
    v_all = np.array([p[-1] for p in pairs]); slow = np.array([p[-1] for p in pairs if max(p[2], p[3]) <= 1.0])
    kids = [('Schwartz verySlow', 'Pinzone centreOne'), ('Schwartz verySlow', 'Pinzone centreTwo'), ('Schwartz slow', 'Pinzone centreOne'),
            ('Schwartz slow', 'Pinzone centreTwo'), ('Schwartz free', 'Pinzone centreOne'), ('Schwartz free', 'Pinzone centreTwo'),
            ('Pinzone centreOne', 'Pinzone centreTwo')]
    kv = np.array([rmse(REF[a]['m'], REF[b]['m']) for a, b in kids])
    near = ['Moreira 0.42', 'Moreira 0.56', 'Fukuchi T01 All', 'Lencioni <0.8']
    R['F3_lab_to_lab'] = dict(adult_speed_matched=dict(n=len(v_all), median=float(np.median(v_all)), p90=float(np.percentile(v_all, 90)),
                                                       max=float(v_all.max())),
                              adult_speed_matched_slow=dict(n=len(slow), median=float(np.median(slow)), p90=float(np.percentile(slow, 90)),
                                                            max=float(slow.max()), pairs=[(a, b, round(x, 2)) for a, b, sa, sb, x in pairs if max(sa, sb) <= 1.0]),
                              children=dict(n=len(kv), median=float(np.median(kv)), max=float(kv.max())),
                              ours_vs_slow_refs={s: [round(R['rmse'][s][k], 1) for k in near] for s in SER},
                              ours_percentile_in_slow_pairs={s: [float(np.mean(slow <= R['rmse'][s][k]) * 100) for k in near] for s in SER},
                              ours_above_max_slow_pair={s: bool(min(R['rmse'][s][k] for k in near) > slow.max()) for s in SER})
    R['_pairs_all'] = v_all; R['_pairs_slow'] = slow

    # ---- F8: speed trend, mixed model ----
    xs, g = LS.speed.values, LS.subject.values
    C8 = {}
    for f, col in (('peak', 'peak_of_mean'), ('stance', 'stance')):
        y = LS[col].values
        X = np.c_[np.ones(len(xs)), xs]; bo = np.linalg.lstsq(X, y, rcond=None)[0]; res = y - X @ bo; s2 = res @ res / (len(y) - 2)
        b, cov, vu, ve = mixed_fit(xs, y, g)
        out = {}
        for sp_name, v0 in (('at_0.55', 0.55), ('at_our_speed', our_speed)):
            x0 = np.array([1, v0]); m = float(x0 @ b); se_m = float(np.sqrt(x0 @ cov @ x0)); sd_p = float(np.sqrt(vu + ve + se_m ** 2))
            # cluster bootstrap over subjects for the mean prediction
            us = np.unique(g); bs = []
            for _ in range(400):
                pick = rng.choice(us, len(us)); ix = np.concatenate([np.where(g == p)[0] for p in pick])
                bb = np.linalg.lstsq(X[ix], y[ix], rcond=None)[0]; bs.append(x0 @ bb)
            out[sp_name] = dict(speed=v0, expected=m, se_mean=se_m, cluster_boot_se=float(np.std(bs)), sd_person=sd_p,
                                p5=m - 1.645 * sd_p, p2_5=m - 1.96 * sd_p, old_ols_expected=float(x0 @ bo),
                                old_ols_halfwidth=float(1.96 * np.sqrt(s2 * (1 + x0 @ np.linalg.inv(X.T @ X) @ x0))))
        local = LS[LS.speed < 1.0]; bl, covl, vul, vel = mixed_fit(local.speed.values, local[col].values, local.subject.values)
        x0 = np.array([1, our_speed])
        out['local_below_1.0'] = dict(n_points=len(local), n_subjects=int(local.subject.nunique()), expected=float(x0 @ bl),
                                      sd_person=float(np.sqrt(vul + vel + x0 @ covl @ x0)), slope=float(bl[1]))
        out.update(slope_mixed=float(b[1]), slope_ols=float(bo[1]), var_between=vu, var_within=ve, n_points=len(y),
                   n_subjects=int(len(np.unique(g))))
        C8[f] = out
    trials = L[L.age >= 18]
    C8['coverage'] = dict(trials_below_0_6=int((trials.speed < 0.6).sum()), subjects_below_0_6=int(trials[trials.speed < 0.6].subject.nunique()),
                          trials_below_0_5=int((trials.speed < 0.5).sum()), subjects_below_0_5=int(trials[trials.speed < 0.5].subject.nunique()),
                          subject_bin_points_below_0_6=int((LS.speed < 0.6).sum()), min_speed=float(trials.speed.min()))
    R['F8_speed_trend'] = C8
    cut_p5 = float(np.percentile(hp, 5)); cut_sm = C8['peak']['at_our_speed']['p5']; cut_sm25 = C8['peak']['at_our_speed']['p2_5']

    # ---- F2: stroke map at each cut-off, pass level, fair peaks ----
    PP = {s: {cls: pass_vals(*O[cls][s], peak_ours_fair)[0] for cls in O} for s in SER}
    PPold = {s: {cls: pass_vals(*O[cls][s], peak_ours_old)[0] for cls in O} for s in SER}
    cuts = {'VC_p5_preferred_speed': cut_p5, 'speed_matched_p5': cut_sm, 'speed_matched_p2.5': cut_sm25, 'old_speed_matched_46.6': 46.61}
    F2 = {}
    for cn, cv in cuts.items():
        F2[cn] = dict(cut=cv, stroke_more_below=float(np.mean(p_more < cv) * 100), stroke_less_below=float(np.mean(p_less < cv) * 100),
                      stroke_Nside_below=float(np.mean(pN < cv) * 100), healthy_VC_below=float(np.mean(hp < cv) * 100),
                      ours={s: dict(normal_above=float(np.mean(PP[s]['normal'] >= cv) * 100), stiff_below=float(np.mean(PP[s]['stiff'] < cv) * 100),
                                    normal_above_oldpeak=float(np.mean(PPold[s]['normal'] >= cv) * 100),
                                    n_normal=len(PP[s]['normal']), n_stiff=len(PP[s]['stiff'])) for s in SER})
    R['F2_cutoffs'] = F2
    R['_PP'] = PP

    # ---- F4: error model of the Pi pass-level swing peak vs the iPad ----
    def pairs_leg(leg):
        x, y, P = [], [], []
        for r in rows:
            if r['leg'] != leg or not r['ref_cycles'] or not r['model_cycles'] or not np.isfinite(r['ref_peak']) or r['ref_peak'] > 75: continue
            x.append(peak_ours_fair(np.array([c for c, _ in r['ref_cycles']])).mean())
            y.append(peak_ours_fair(np.array([c for c, _ in r['model_cycles']])).mean()); P.append(f"{r['walk']}:{r['pass_']}")
        return np.array(x), np.array(y), P
    EM = {}
    for leg in 'LR':
        x, y, P = pairs_leg(leg)
        b1, b0 = np.polyfit(x, y, 1); res = y - (b0 + b1 * x); sd = float(np.sqrt(res @ res / (len(x) - 2)))
        boot = []
        for _ in range(2000):
            ix = rng.integers(0, len(x), len(x))
            if np.ptp(x[ix]) < 5: continue
            bb1, bb0 = np.polyfit(x[ix], y[ix], 1); rr = y[ix] - (bb0 + bb1 * x[ix])
            boot.append((bb0, bb1, np.sqrt(rr @ rr / max(1, len(ix) - 2)), np.mean(y[ix] - x[ix])))
        boot = np.array(boot)
        EM[leg] = dict(n_passes=len(x), ipad_range=[float(x.min()), float(x.max())], bias=float(np.mean(y - x)), sd_diff=float(np.std(y - x, ddof=1)),
                       intercept=float(b0), slope=float(b1), resid_sd=sd, slope_ci90=np.percentile(boot[:, 1], [5, 95]).tolist(),
                       resid_sd_ci90=np.percentile(boot[:, 2], [5, 95]).tolist(), bias_ci90=np.percentile(boot[:, 3], [5, 95]).tolist(),
                       bias_at_50=float(b0 + b1 * 50 - 50), _boot=boot, _xy=(x, y))
        xo, yo = [], []
        for r in rows:
            if r['leg'] == leg and r['ref_cycles'] and r['model_cycles'] and np.isfinite(r['ref_peak']) and r['ref_peak'] <= 75:
                xo.append(peak_ours_old(np.array([c for c, _ in r['ref_cycles']])).mean()); yo.append(peak_ours_old(np.array([c for c, _ in r['model_cycles']])).mean())
        EM[leg]['slope_oldpeak'] = float(np.polyfit(xo, yo, 1)[0]); EM[leg]['resid_sd_oldpeak'] = float(np.std(np.array(yo) - np.polyval(np.polyfit(xo, yo, 1), xo), ddof=2))
    R['F4_error_model'] = EM

    def sim(leg, n_rep=600, k_pass=1, params='boot'):
        out = {d: dict(auc=[], sens_recal=[], sens_labcut=[], spec_labcut=[]) for d in ('lower_peak', 'Pside', 'Nside')}
        bt = EM[leg]['_boot']
        for i in range(n_rep):
            if params == 'none': a0, a1, sd = 0.0, 1.0, 0.0
            elif params == 'zero_mean': a0, a1, sd = 0.0, 1.0, EM[leg]['sd_diff']
            else: a0, a1, sd = bt[rng.integers(len(bt))][:3]
            sd = sd / np.sqrt(k_pass)
            meas = lambda t: a0 + a1 * t + rng.normal(0, sd, np.shape(t))
            dd = rng.choice(fuk_d, len(hp)) * rng.choice([-1, 1], len(hp))
            hL, hR = meas(hp - dd / 2), meas(hp + dd / 2); mP, mN = meas(pP), meas(pN)
            scores = {'lower_peak': (np.minimum(hL, hR), np.minimum(mP, mN)), 'Pside': (hL, mP), 'Nside': (hL, mN)}
            for dname, (h, st) in scores.items():
                o = out[dname]; o['auc'].append(auc(h, st)); c5 = np.percentile(h, 5)
                o['sens_recal'].append(np.mean(st < c5) * 100)
                labc = np.percentile(np.minimum(hp - np.abs(dd) / 2, hp + np.abs(dd) / 2) if dname == 'lower_peak' else hp - dd / 2, 5)
                o['sens_labcut'].append(np.mean(st < labc) * 100); o['spec_labcut'].append(np.mean(h >= labc) * 100)
        return {d: {k: [float(np.mean(v)), float(np.percentile(v, 5)), float(np.percentile(v, 95))] for k, v in o.items()} for d, o in out.items()}
    R['F4_detection'] = {'no_device_error': sim('L', 300, params='none'),
                         'old_zero_mean_L': sim('L', 300, params='zero_mean'), 'old_zero_mean_R': sim('R', 300, params='zero_mean'),
                         'pi_L_1pass': sim('L'), 'pi_R_1pass': sim('R'), 'pi_L_3pass': sim('L', k_pass=3), 'pi_R_3pass': sim('R', k_pass=3)}

    # ---- F5: stiff vs normal, pass level, Pi only ----
    F5 = {}
    for s in ('piL', 'piR', 'ipad'):
        a, b = PP[s]['normal'], PP[s]['stiff']
        bs = [auc(rng.choice(a, len(a)), rng.choice(b, len(b))) for _ in range(2000)]
        F5[s] = dict(n_normal_passes=len(a), n_stiff_passes=len(b), auc=auc(a, b), auc_ci90=np.percentile(bs, [5, 95]).tolist(),
                     normal=[round(v, 1) for v in sorted(a)], stiff=[round(v, 1) for v in sorted(b)],
                     cycle_level_auc_fair=auc(peak_ours_fair(ON[s][0]), peak_ours_fair(OS[s][0])), circular=(s == 'ipad'))
    R['F5_stiff'] = F5

    # ---- F6: leg-to-leg asymmetry from different passes ----
    nL, nR = PP['piL']['normal'], PP['piR']['normal']; iL, iR = [], []
    for r in rows:
        if r['ref_cycles'] and np.isfinite(r['ref_peak']) and 40 <= r['ref_peak'] <= 75:
            (iL if r['leg'] == 'L' else iR).append(peak_ours_fair(np.array([c for c, _ in r['ref_cycles']])).mean())
    iL, iR = np.array(iL), np.array(iR)
    sd1 = float(np.sqrt(nL.var(ddof=1) + nR.var(ddof=1)))
    biasLR = float(nL.mean() - nR.mean()); ipadLR = float(iL.mean() - iR.mean())
    p95 = float(np.percentile(np.abs(fuk_d), 95)); p95_ci = np.percentile([np.percentile(np.abs(rng.choice(fuk_d, len(fuk_d))), 95) for _ in range(2000)], [5, 95]).tolist()
    AS = np.abs(pP - pN); spec = {}
    off = EM['L']['bias'] - EM['R']['bias']                       # device L-R offset on matched passes (vs iPad)
    se_off = float(np.std(EM['L']['_boot'][:, 3]) ** 2 + np.std(EM['R']['_boot'][:, 3]) ** 2) ** 0.5
    sd_dev = float(np.hypot(EM['L']['sd_diff'], EM['R']['sd_diff']))   # device error of one L pass minus one R pass
    for model, sdp in (('device_error_only', sd_dev), ('device_plus_pass_to_pass', sd1)):
        for k in (1, 2, 4, 8):
            for cal in ('uncalibrated', 'calibrated'):
                o_ = off if cal == 'uncalibrated' else rng.normal(0, se_off, 20000)
                sgn = rng.choice([-1, 1], 20000)
                hs = np.abs(rng.choice(fuk_d, 20000) * sgn + o_ + rng.normal(0, sdp / np.sqrt(k), 20000))
                ss = np.abs(rng.choice(AS, 20000) * sgn + o_ + rng.normal(0, sdp / np.sqrt(k), 20000))
                spec[f'{model}|{k}_passes_per_leg|{cal}'] = dict(healthy_flagged_pct=float(np.mean(hs > p95) * 100),
                                                                 stroke_flagged_pct=float(np.mean(ss > p95) * 100))
    R['F6_asymmetry'] = dict(pi_LR_mean_diff_unmatched=biasLR, ipad_LR_mean_diff_unmatched=ipadLR, device_LR_offset_matched=off,
                             device_LR_offset_se=se_off, sd_device_one_pass_pair=sd_dev, sd_pi_one_pass_pair_observed=sd1,
                             n_passes_L=len(nL), n_passes_R=len(nR), threshold_p95=p95, threshold_p95_ci90=p95_ci, n_healthy=len(fuk_d),
                             stroke_above_threshold_pct=float(np.mean(AS > p95) * 100), simulation=spec)

    # ---- F7: equivalence (joint bootstrap over our passes and healthy people) ----
    EQ = {}
    for k in ('Fukuchi T01 All', 'Moreira 0.56', 'Lencioni <0.8', 'VC able'):
        H = REF[k]['S']; hpk, hst = peak_ref(H), stance(H)
        for s in SER:
            C, keys_ = ON[s]
            u = np.array(list(dict.fromkeys(keys_))); idx = {p: np.where(keys_ == p)[0] for p in u}
            for f in ('peak', 'stance', 'rom'):
                ofn = {'peak': peak_ours_fair, 'stance': stance, 'rom': lambda C_: peak_ours_fair(C_) - stance(C_)}[f]
                hv = {'peak': hpk, 'stance': hst, 'rom': hpk - hst}[f]; ov = ofn(C)
                bs = []
                for _ in range(1500):
                    pick = np.concatenate([idx[p] for p in rng.choice(u, len(u))]); bs.append(ov[pick].mean() - rng.choice(hv, len(hv)).mean())
                lo, hi = np.percentile(bs, [5, 95])
                EQ[f'{k}|{s}|{f}'] = dict(diff=float(ov.mean() - hv.mean()), lo=float(lo), hi=float(hi), inside5=bool(-5 <= lo and hi <= 5))
    R['F7_equivalence'] = EQ
    R['F7_count_inside'] = {f: {s: int(sum(EQ[f'{k}|{s}|{f}']['inside5'] for k in ('Fukuchi T01 All', 'Moreira 0.56', 'Lencioni <0.8', 'VC able')))
                                for s in SER} for f in ('peak', 'stance', 'rom')}
    R['F7_point_inside'] = {f: {s: int(sum(abs(EQ[f'{k}|{s}|{f}']['diff']) <= 5 for k in ('Fukuchi T01 All', 'Moreira 0.56', 'Lencioni <0.8', 'VC able')))
                                for s in SER} for f in ('peak', 'stance', 'rom')}

    # ---- F9: Pi-left bias, matched passes vs cycle means ----
    R['F9_piL_bias'] = dict(matched_pass_bias_fair=EM['L']['bias'], matched_pass_bias_ci90=EM['L']['bias_ci90'],
                            cycle_mean_gap_old=float(peak_ours_old(ON['ipad'][0]).mean() - peak_ours_old(ON['piL'][0]).mean()),
                            cycle_mean_gap_fair=float(peak_ours_fair(ON['ipad'][0]).mean() - peak_ours_fair(ON['piL'][0]).mean()))
    R['_O'] = O
    return R


RESULTS = {k: analyse(k) for k in SETS}

# old EQ4 count (as published)
old_eq4 = OLD_EXT['EQ4']
RES['F7_old_count_inside'] = {f: {s: int(sum(-5 <= old_eq4[f'{k}|{s}|{f}']['lo'] and old_eq4[f'{k}|{s}|{f}']['hi'] <= 5
                                             for k in ('Fukuchi T01 All', 'Moreira 0.56', 'Lencioni <0.8', 'VC able'))) for s in SER}
                              for f in ('peak', 'stance', 'rom')}
RES['F7_old_point_inside'] = {f: {s: int(sum(abs(old_eq4[f'{k}|{s}|{f}']['diff']) <= 5 for k in ('Fukuchi T01 All', 'Moreira 0.56', 'Lencioni <0.8', 'VC able')))
                                  for s in SER} for f in ('peak', 'stance', 'rom')}
RES['F9_counts'] = dict(claimed=451, datasets={'Moreira': 16, 'Fukuchi': 42, 'Helwig': 10, 'Schwartz (children)': 83, 'Pinzone (children)': 81 + 31,
                                               'Van Criekinge able': len(VA), 'Lencioni all': int(L.subject.nunique()),
                                               'Lencioni adults used': int(L[L.age >= 18].subject.nunique())},
                        used_total=16 + 42 + 10 + 83 + 112 + len(VA) + int(L[L.age >= 18].subject.nunique()),
                        used_adults=16 + 42 + 10 + len(VA) + int(L[L.age >= 18].subject.nunique()))
RES['old'] = dict(B2=dict(n=OLD_EXT['B2']['n_pairs'], median=OLD_EXT['B2']['median'], p90=OLD_EXT['B2']['p90']),
                  speed_trend=OLD_EXT['C_speed_trend']['peak'], S=OLD_EXT['S'], deep_D=OLD_DEEP['D'])


def clean(o):
    if isinstance(o, dict): return {k: clean(v) for k, v in o.items() if not str(k).startswith('_')}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)): return round(float(o), 3)
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, np.ndarray): return clean(o.tolist())
    if isinstance(o, np.bool_): return bool(o)
    return o


RES.update({k: clean(v) for k, v in RESULTS.items()})
json.dump(RES, open(f'{F}/results.json', 'w'), indent=1)

# ====================== figures (primary set: cap35 + fair peak) ======================
P = RESULTS['cap35']; P25 = RESULTS['cap25']
# fig 1: old vs fair swing peak
fig, ax = plt.subplots(figsize=(8, 4.2))
xx = np.arange(3); w = 0.25
ax.bar(xx - w, [P25['F1_peak'][s]['old'] for s in SER], w, color=GREY, label='old: larger of two peaks per cycle (2.5 s cap)')
ax.bar(xx, [P25['F1_peak'][s]['fair_opening'] for s in SER], w, color='#9aa7b8', label='fair: one peak per stride (2.5 s cap)')
ax.bar(xx + w, [P['F1_peak'][s]['fair_opening'] for s in SER], w, color=[COL[s] for s in SER], label='fair, stride cap 3.5 s (primary)')
for i, s in enumerate(SER):
    for dx, v in ((-w, P25['F1_peak'][s]['old']), (0, P25['F1_peak'][s]['fair_opening']), (w, P['F1_peak'][s]['fair_opening'])):
        ax.text(i + dx, v + 0.5, f'{v:.1f}', ha='center', fontsize=8)
ax.axhspan(RESULTS['cap35']['F8_speed_trend']['peak']['at_our_speed']['p5'], RESULTS['cap35']['F8_speed_trend']['peak']['at_our_speed']['expected'], color='#eef3ea', zorder=0)
ax.set_xticks(xx); ax.set_xticklabels([NAME[s] for s in SER]); ax.set_ylabel('mean swing peak, normal passes (deg)'); ax.set_ylim(30, 62)
ax.legend(fontsize=8, loc='upper right')
ax.set_title('Counting one peak per stride lowers our swing peak by about 5 deg', loc='left', fontsize=11)
fig.tight_layout(); fig.savefig(f'{F}/fig/r1_swing_peak_definition.png'); plt.close(fig)

# fig 2: stroke map at both cut-offs
fig, ax = plt.subplots(figsize=(9, 4.6))
yy = {'healthy VC': 5, 'stroke more-affected': 4, 'iPad': 2.6, 'Pi left': 1.8, 'Pi right': 1.0}
ax.scatter(hp, np.full(len(hp), 5) + rng.uniform(-0.25, 0.25, len(hp)), s=10, color=GREY, alpha=0.6)
ax.scatter(p_more, np.full(len(p_more), 4) + rng.uniform(-0.25, 0.25, len(p_more)), s=14, color=PLUM, alpha=0.8)
for s, yv in (('ipad', 2.6), ('piL', 1.8), ('piR', 1.0)):
    ax.scatter(P['_PP'][s]['normal'], np.full(len(P['_PP'][s]['normal']), yv + 0.12), s=28, color=COL[s], marker='o')
    ax.scatter(P['_PP'][s]['stiff'], np.full(len(P['_PP'][s]['stiff']), yv - 0.12), s=28, color=COL[s], marker='D', facecolor='none')
c1 = P['F2_cutoffs']['VC_p5_preferred_speed']['cut']; c2 = P['F2_cutoffs']['speed_matched_p5']['cut']
ax.axvline(c1, color='k', ls=':', lw=1); ax.axvline(c2, color='#a04a1c', ls='--', lw=1)
ax.text(c1 + 0.5, 5.55, f'healthy p5, preferred speed {c1:.1f}', fontsize=8)
ax.text(c2 - 0.5, 5.55, f'healthy p5 at our pace {c2:.1f}', fontsize=8, ha='right', color='#a04a1c')
ax.set_yticks(list(yy.values())); ax.set_yticklabels(['healthy adults (VC, 138)', 'stroke, lower-peak leg (50)', 'ours iPad', 'ours Pi left', 'ours Pi right'])
ax.set_xlabel('swing peak (deg); ours: one dot per pass, circle = normal, diamond = stiff'); ax.set_xlim(0, 80); ax.set_ylim(0.4, 5.9)
f2a, f2b = P['F2_cutoffs']['VC_p5_preferred_speed'], P['F2_cutoffs']['speed_matched_p5']
ax.set_title(f"With fair peaks many of our NORMAL passes fall below either cut-off ({f2a['ours']['piL']['normal_above']:.0f}-"
             f"{f2b['ours']['ipad']['normal_above']:.0f}% above)", loc='left', fontsize=10.5)
fig.tight_layout(); fig.savefig(f'{F}/fig/r2_stroke_map_two_cutoffs.png'); plt.close(fig)

# fig 3: error model scatter
fig, axs = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True)
for ax, leg in zip(axs, 'LR'):
    e = P['F4_error_model'][leg]; x, y = e['_xy']
    ax.scatter(x, y, color=COL['pi' + leg], s=30); xl = np.array([15, 75]); ax.plot(xl, xl, color=GREY, ls=':', lw=1, label='identity')
    ax.plot(xl, e['intercept'] + e['slope'] * xl, color=COL['pi' + leg], label=f"fit: slope {e['slope']:.2f} (90% CI {e['slope_ci90'][0]:.2f}-{e['slope_ci90'][1]:.2f}), resid SD {e['resid_sd']:.1f}")
    ax.set_xlabel('iPad pass swing peak (deg)'); ax.set_title(f"Pi {'left' if leg == 'L' else 'right'}: {e['n_passes']} passes", loc='left', fontsize=10)
    ax.legend(fontsize=7.5, loc='upper left')
axs[0].set_ylabel('Pi pass swing peak (deg)')
fig.suptitle('Pi error vs iPad: few passes, slope uncertain; range compression not established for both legs', x=0.01, ha='left', fontsize=11)
fig.tight_layout(); fig.savefig(f'{F}/fig/r3_pi_error_model.png'); plt.close(fig)

# fig 4: detection AUC under three leg definitions
fig, ax = plt.subplots(figsize=(9, 4.3))
conds = [('no_device_error', 'no device error'), ('old_zero_mean_L', 'old: zero-mean noise (L SD)'), ('pi_L_1pass', 'Pi L model, 1 pass'),
         ('pi_R_1pass', 'Pi R model, 1 pass'), ('pi_L_3pass', 'Pi L model, 3 passes'), ('pi_R_3pass', 'Pi R model, 3 passes')]
for j, (dn, dc) in enumerate((('lower_peak', '#333333'), ('Nside', PLUM), ('Pside', '#bbbbbb'))):
    v = [P['F4_detection'][c][dn]['auc'] for c, _ in conds]
    ax.errorbar(np.arange(len(conds)) + (j - 1) * 0.2, [a[0] for a in v], yerr=[[a[0] - a[1] for a in v], [a[2] - a[0] for a in v]], fmt='o',
                color=dc, capsize=3, label={'lower_peak': 'lower-peak leg (both groups)', 'Nside': 'Nside label = paretic', 'Pside': 'Pside label = paretic'}[dn])
ax.axhline(0.5, color=GREY, lw=0.8)
ax.set_xticks(range(len(conds))); ax.set_xticklabels([c for _, c in conds], fontsize=8, rotation=15); ax.set_ylabel('AUC healthy vs stroke (swing peak)')
ax.set_ylim(0.4, 0.9); ax.legend(fontsize=8, loc='lower left')
ax.set_title('Stroke detection by swing peak: AUC depends more on the leg definition than on our device error', loc='left', fontsize=10.5)
fig.tight_layout(); fig.savefig(f'{F}/fig/r4_detection_auc.png'); plt.close(fig)

# fig 5: lab-to-lab speed matched
fig, ax = plt.subplots(figsize=(8.5, 4.2))
old_b2 = [v for *_, v in OLD_EXT['B2']['with_new']]
data = [P['_pairs_all'], P['_pairs_slow']]
ax.boxplot(data, positions=[0, 1], widths=0.5, showfliers=False)
for i, d in enumerate(data): ax.scatter(i + rng.uniform(-0.15, 0.15, len(d)), d, s=10, color=GREY)
for j, s in enumerate(SER):
    v = P['F3_lab_to_lab']['ours_vs_slow_refs'][s]; ax.scatter([2.0 + (j - 1) * 0.2] * len(v), v, color=COL[s], s=30, label=NAME[s])
ax.set_xticks([0, 1, 2]); ax.set_xticklabels(['adult labs, speed\nwithin 0.15 m/s', 'same, both\n<= 1.0 m/s', 'ours vs 4 slow\nreferences'])
ax.set_ylabel('curve RMSE (deg)'); ax.legend(fontsize=8)
ax.set_title('Speed-matched adult labs differ by less than our gap to slow healthy walking', loc='left', fontsize=10.5)
fig.tight_layout(); fig.savefig(f'{F}/fig/r5_lab_to_lab_speed_matched.png'); plt.close(fig)

# fig 6: speed trend with mixed model
fig, ax = plt.subplots(figsize=(8.5, 4.3))
ax.scatter(LS.speed, LS.peak_of_mean, s=12, color=GREY, label='Lencioni adult, one speed bin')
c8 = P['F8_speed_trend']['peak']; xs_ = np.linspace(0.25, 2.3, 50)
bm = c8['at_our_speed']['expected'] - c8['slope_mixed'] * P['speed_moreira_rel']
ax.plot(xs_, bm + c8['slope_mixed'] * xs_, color='k', label='random-intercept fit')
ax.axvspan(0.25, 0.6, color='#fdf0e8', zorder=0, label=f"< 0.6 m/s: {P['F8_speed_trend']['coverage']['subjects_below_0_6']} people")
for j, s in enumerate(SER):
    ax.errorbar(P['speed_moreira_rel'] + (j - 1) * 0.03, P['F1_peak'][s]['fair_opening'], fmt='D', color=COL[s], label=f'ours {NAME[s]} (fair peak)')
ax.set_xlabel('walking speed (m/s)'); ax.set_ylabel('swing peak (deg)'); ax.legend(fontsize=7.5, loc='lower right')
ax.set_title(f"Expected at our pace {c8['at_our_speed']['expected']:.0f} deg (p5 {c8['at_our_speed']['p5']:.0f}); extrapolated, few slow walkers",
             loc='left', fontsize=10.5)
fig.tight_layout(); fig.savefig(f'{F}/fig/r6_speed_trend_mixed.png'); plt.close(fig)

print(json.dumps({k: RES['cap35'][k] for k in ('stride_s', 'speed_moreira_rel', 'speed_lencioni_rel', 'counts', 'F1_peak')}, indent=1))
