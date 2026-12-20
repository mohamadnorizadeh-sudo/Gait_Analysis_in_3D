import sys, glob, json
import numpy as np
R='/home/claude/gait_analysis_in_3d'; sys.path.insert(0,R+'/scripts'); sys.path.insert(0,R)
import train_angle_model as T
from gait3d.angle_model import leg_features, valid, OWN_FEATURE_VERSION
src=open('/home/claude/work/lab1215/score_lab.py').read(); exec(src[:src.index('out={}; pool=')])
S=json.load(open(W+'/out_lab/summary_lab.json'))
D=[]
for n in range(1,10):
    pid=f'P{n:03d}'; rec=glob.glob(f'{U}/{pid}/rpi/side_session_*')[0]
    tp,P=T.load_session(rec); A=np.genfromtxt(rec+'/angles.csv',delimiter=',',names=True,dtype=None,encoding=None)
    tau=tp-A['t'][0]; o=S[pid]['pi']; tr=tau+o['offset']+o['drift']*tau
    tl,Y=load_lab(n); Yp=np.column_stack([interp_nan(tr,tl,Y[:,j]) for j in range(2)])
    f=lambda c: np.array([float(x) if str(x) not in('','nan','None') else np.nan for x in A[c]])
    live=np.column_stack([f('L_model'),f('R_model')])[:len(tp)]
    st=score(tr,live,tl,Y)                                   # lab strides (walking only)
    walk=np.zeros((len(tp),2),bool); stiff=np.zeros((len(tp),2),bool)
    for j in range(2):
        for r in st[j]:
            m=(tr>=r[0])&(tr<=r[0]+r[1]); walk[m,j]=True
            if r[2]<35: stiff[m,j]=True
    D.append(dict(pid=pid,tr=tr,tl=tl,Y=Y,Yp=Yp,Xs=leg_features(P,OWN_FEATURE_VERSION),V=valid(P),live=live,walk=walk,stiff=stiff))
    print(pid,'frames',len(tp),'walking L/R %d/%d, stiff L/R %d/%d'%(walk[:,0].sum(),walk[:,1].sum(),stiff[:,0].sum(),stiff[:,1].sum()))
def labels(d,variant):
    Yt=d['Yp'].copy(); Yt[~d['V']]=np.nan
    if variant in('walk','walk_nostiff'): Yt[~d['walk']]=np.nan
    if variant=='walk_nostiff': Yt[d['stiff']]=np.nan
    return Yt
def summarize(name,preds):
    res={}
    for sub in('all','normal','stiff'):
        for j,leg in enumerate('LR'):
            rows=[]
            for d,p in zip(D,preds):
                r=score(d['tr'],p,d['tl'],d['Y'])[j]
                if len(r): rows.append(np.column_stack([r,np.full(len(r),int(d['pid'][1:]))]))
            Rw=np.vstack(rows)
            if sub=='normal': Rw=Rw[Rw[:,2]>=35]
            if sub=='stiff': Rw=Rw[Rw[:,2]<35]
            s=stats(Rw); res[sub+'_'+leg]=s
            print('%-14s %-6s %s: n %4d/%4d med %4.1f bias %+5.1f sd %4.1f in5 %3.0f%% in10 %3.0f%% stance %+4.1f'%(name,sub,leg,s['n'],s['found'],s['median'],s['bias'],s['sd'],s['within5'],s['within10'],s['stance_bias']))
    return res
out={}
out['live_1person']=summarize('live 1-person',[d['live'] for d in D])
perp={}
for variant in('walk','walk_nostiff','all_frames'):
    preds=[]
    for i,d in enumerate(D):
        tr_=[q for k,q in enumerate(D) if k!=i]
        Xtr=[np.vstack([q['Xs'][j] for q in tr_]) for j in range(2)]; Ytr=np.vstack([labels(q,variant) for q in tr_])
        ms=T.fit(Xtr,Ytr,'gbm',OWN_FEATURE_VERSION)
        preds.append(T.predict(ms,d['Xs'],d['V']))
    out['lopo_'+variant]=summarize('LOPO '+variant,preds); perp[variant]=preds
# per participant for the 'walk' variant
print('per participant, LOPO walk (all strides): median |err| / within 5%')
pp={}
for d,p,l in zip(D,perp['walk'],[d['live'] for d in D]):
    a=score(d['tr'],p,d['tl'],d['Y']); b=score(d['tr'],l,d['tl'],d['Y'])
    sa=[stats(a[j]) for j in range(2)]; sb=[stats(b[j]) for j in range(2)]
    pp[d['pid']]={'new':sa,'old':sb}
    print(d['pid'],' | '.join('%s new %.1f/%.0f%% bias %+.1f (old %.1f/%.0f%% bias %+.1f)'%(leg,sa[j]['median'],sa[j]['within5'],sa[j]['bias'],sb[j]['median'],sb[j]['within5'],sb[j]['bias']) for j,leg in enumerate('LR')))
    np.savetxt(f"{W}/out_lab/{d['pid']}_lopo9_pred.csv",np.column_stack([d['tr'],d['Yp'],l,p]),delimiter=',',fmt='%.3f',header='t_lab,lab_L,lab_R,old_L,old_R,new_L,new_R',comments='')
out['per_participant_walk']=pp
json.dump(out,open(W+'/out_lab/lopo9_summary.json','w'),indent=1)
