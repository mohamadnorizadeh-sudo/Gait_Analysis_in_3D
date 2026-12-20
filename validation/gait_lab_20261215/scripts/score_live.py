import sys, os, json, glob, argparse, io, contextlib
import numpy as np
R='/home/claude/gait_analysis_in_3d'
sys.path.insert(0, R+'/scripts'); sys.path.insert(0, R)
import train_angle_model as T
U='/mnt/user-data/uploads/Downloads/Gait_Analysis/2026-12-15_gait_lab'
W='/home/claude/work/lab1215'
a=argparse.Namespace(sync='3,100', off_min=-120.0, off_max=120.0, speed=12.0, labels='near', features='own')
allrows={0:[],1:[]}; summ={}
for n in range(2,10):
    pid='P%03d'%n
    rec=glob.glob(f'{U}/{pid}/rpi/side_session_*')[0]
    ref=f'{W}/{pid}_ref_clean.csv'
    print('=====',pid)
    s=T.prepare(rec, ref, a)
    A=np.genfromtxt(rec+'/angles.csv', delimiter=',', names=True, dtype=None, encoding=None)
    kt=np.array([json.loads(l)['t'] for l in open(rec+'/keypoints.jsonl')])
    pred=np.full((len(kt),2), np.nan)
    for j,c in enumerate(['L_model','R_model']):
        v=np.array([float(x) if str(x) not in ('','nan','None') else np.nan for x in A[c]])
        idx=np.searchsorted(A['t'], kt); idx=np.clip(idx,0,len(A)-1)
        near=np.abs(A['t'][idx]-kt)<0.08
        pred[near,j]=v[idx[near]]
    print('  frames %d, model output present L %.0f%% R %.0f%%, passes %d' % (len(kt), 100*np.mean(~np.isnan(pred[:,0])), 100*np.mean(~np.isnan(pred[:,1])), len(s['passes'])))
    rows=T.strict_rows(pred, s, key0=n*100)
    res=T.strict_report(pid, rows)
    T.agreement('live', pred, s)
    summ[pid]=dict(res=res, passes=len(s['passes']), dur=float(kt[-1]-kt[0]))
    for j in range(2): allrows[j].append(rows[j])
    np.savetxt(f'{W}/out/{pid}_pi_vs_ipad.csv', np.column_stack([s['tr'], s['Y'], pred]), delimiter=',', fmt='%.3f', header='t_ref,ipad_L,ipad_R,pi_L,pi_R', comments='')
print('===== POOLED P002-P009')
pooled=T.strict_report('pooled', {j:np.vstack(allrows[j]) for j in range(2)})
summ['pooled']=dict(res=pooled)
json.dump(summ, open(f'{W}/out/summary.json','w'), indent=1)
