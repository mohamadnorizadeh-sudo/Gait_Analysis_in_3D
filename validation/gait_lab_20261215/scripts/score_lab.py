import sys, glob, json, csv
import numpy as np
from scipy.signal import find_peaks, medfilt
U='/mnt/user-data/uploads/Downloads/Gait_Analysis/2026-12-15_gait_lab'; W='/home/claude/work/lab1215'
def load_lab(n):
    a=np.genfromtxt(f'{W}/lab/P{n:03d}_lab_knee_flexion.csv',delimiter=',',names=True)
    return a['Time_s'], np.column_stack([a['Left_Knee_FlexExt_deg'],a['Right_Knee_FlexExt_deg']])
def load_pi(n):
    rec=glob.glob(f'{U}/P{n:03d}/rpi/side_session_*')[0]
    A=np.genfromtxt(rec+'/angles.csv',delimiter=',',names=True,dtype=None,encoding=None)
    f=lambda c: np.array([float(x) if str(x) not in('','nan','None') else np.nan for x in A[c]])
    return A['t']-A['t'][0], np.column_stack([f('L_model'),f('R_model')])
def load_ipad(n):
    a=np.genfromtxt(f'{W}/P{n:03d}_ref_clean.csv',delimiter=',',names=True)
    X=np.column_stack([a['flex_L'],a['flex_R']]).astype(float)
    X[a['conf_L']<=0,0]=np.nan; X[a['conf_R']<=0,1]=np.nan
    return a['t'], X
def interp_nan(t,tl,y):
    v=np.interp(t,tl,np.nan_to_num(y)); bad=np.interp(t,tl,np.isnan(y).astype(float))>0.01
    v[bad]=np.nan; v[(t<tl[0])|(t>tl[-1])]=np.nan; return v
def corr_at(o,tp,X,tl,Y):
    rs=[]
    for j in range(2):
        y=interp_nan(tp+o,tl,Y[:,j]); m=~np.isnan(y)&~np.isnan(X[:,j])
        if m.sum()>200: rs.append(np.corrcoef(y[m],X[m,j])[0,1])
    return np.mean(rs) if rs else -2
def align(tp,X,tl,Y,lo=-150,hi=150):
    os_=np.arange(lo,hi,0.1); r=[corr_at(o,tp,X,tl,Y) for o in os_]; o0=os_[int(np.argmax(r))]
    os2=np.arange(o0-0.3,o0+0.3,0.01); r2=[corr_at(o,tp,X,tl,Y) for o in os2]; o=os2[int(np.argmax(r2))]
    # drift: local offsets in 40 s windows
    mids,offs=[],[]
    for c in np.arange(tp[0]+20,tp[-1]-20,20):
        m=(tp>=c-20)&(tp<c+20)
        if m.sum()<100: continue
        oo=np.arange(o-0.5,o+0.5,0.01); rr=[corr_at(x,tp[m],X[m],tl,Y) for x in oo]
        if max(rr)>0.6: mids.append(c); offs.append(oo[int(np.argmax(rr))])
    d,b=(np.polyfit(mids,offs,1) if len(mids)>=3 else (0.0,o))
    return o,max(r2),b,d,np.round(offs,2).tolist()
def score(tp_ref,X,tl,Y):
    """tp_ref: prediction times on the lab clock. strides cut on lab minima; walking only."""
    Ys=np.column_stack([medfilt(np.nan_to_num(Y[:,j]),9) for j in range(2)])
    both=np.minimum(Ys[:,0],Ys[:,1])>40                     # squats / knee bends: both knees bent together
    excl=np.convolve(both.astype(float),np.ones(400),'same')>0
    rows={0:[],1:[]}
    for j in range(2):
        f=Ys[:,j]; mins=find_peaks(-f,distance=50,prominence=6)[0]
        for m0,m1 in zip(mins[:-1],mins[1:]):
            dur=tl[m1]-tl[m0]
            if not 0.7<=dur<=3.5: continue
            if excl[m0:m1+1].any() or np.isnan(Y[m0:m1+1,j]).any(): continue
            seg=f[m0:m1+1]
            if seg.max()-seg.min()<10: continue             # not a step
            w=(tp_ref>=tl[m0])&(tp_ref<=tl[m1]); q=X[w,j]
            ok=len(q)>=5 and np.mean(~np.isnan(q))>=0.8
            rows[j].append((tl[m0],dur,seg.max(),np.nanmax(q) if ok else np.nan,seg.min(),np.nanmin(q) if ok else np.nan,float(ok)))
    return {j:np.array(rows[j]) if rows[j] else np.zeros((0,7)) for j in range(2)}
def stats(R):
    sc=R[R[:,6]==1]
    if len(sc)<3: return dict(n=int(len(sc)),found=int(len(R)))
    d=sc[:,3]-sc[:,2]; ds=sc[:,5]-sc[:,4]
    return dict(n=int(len(sc)),found=int(len(R)),median=float(np.median(np.abs(d))),bias=float(d.mean()),sd=float(d.std(ddof=1)),
                within5=float(100*np.mean(np.abs(d)<=5)),within10=float(100*np.mean(np.abs(d)<=10)),stance_bias=float(ds.mean()),
                ref_peak=float(np.median(sc[:,2])),stride_s=float(np.median(sc[:,1])))
out={}; pool={'pi':{0:[],1:[]},'ipad':{0:[],1:[]}}
for n in range(1,10):
    pid=f'P{n:03d}'; tl,Y=load_lab(n); out[pid]={}
    for name,loader in (('pi',load_pi),('ipad',load_ipad)):
        if name=='ipad' and n==1: continue
        tp,X=loader(n)
        o,r,b,d,offs=align(tp,X,tl,Y)
        tr=tp+b+d*tp
        R=score(tr,X,tl,Y)
        fr={}
        for j,leg in enumerate('LR'):
            y=interp_nan(tr,tl,Y[:,j]); m=~np.isnan(y)&~np.isnan(X[:,j])
            fr[leg]=dict(r=float(np.corrcoef(y[m],X[m,j])[0,1]),rmse=float(np.sqrt(np.mean((X[m,j]-y[m])**2))),n=int(m.sum()))
        res={leg:{**stats(R[j]),**{'frame_'+k:v for k,v in fr[leg].items()}} for j,leg in enumerate('LR')}
        out[pid][name]=dict(offset=float(b),drift=float(d),sync_r=float(r),res=res)
        for j in range(2): pool[name][j].append(np.column_stack([R[j],np.full(len(R[j]),n)]) if len(R[j]) else np.zeros((0,8)))
        print(f"{pid} {name:4s} clock r {r:.2f} offset {b:+.2f}s drift {d:+.5f} | "+" | ".join(
            f"{leg}: n {res[leg]['n']}/{res[leg]['found']} med {res[leg].get('median',float('nan')):.1f} bias {res[leg].get('bias',float('nan')):+.1f} in5 {res[leg].get('within5',float('nan')):.0f}% in10 {res[leg].get('within10',float('nan')):.0f}% stance {res[leg].get('stance_bias',float('nan')):+.1f} frame r {res[leg]['frame_r']:.2f} rmse {res[leg]['frame_rmse']:.1f}" for leg in 'LR'))
        if name=='pi':
            np.savetxt(f'{W}/out_lab/{pid}_pi_vs_lab.csv',np.column_stack([tr,interp_nan(tr,tl,Y[:,0]),interp_nan(tr,tl,Y[:,1]),X]),delimiter=',',fmt='%.3f',header='t_lab,lab_L,lab_R,pi_L,pi_R',comments='')
            np.savetxt(f'{W}/out_lab/{pid}_strides.csv',np.vstack([np.column_stack([R[j],np.full(len(R[j]),j)]) for j in range(2)]),delimiter=',',fmt='%.3f',header='t_start,dur,lab_peak,pi_peak,lab_min,pi_min,scored,leg(0=L)',comments='')
for name in pool:
    for j,leg in enumerate('LR'):
        R=np.vstack(pool[name][j]); s=stats(R); out.setdefault('pooled',{}).setdefault(name,{})[leg]=s
        print(f"POOLED {name} {leg}: n {s['n']}/{s['found']} med {s['median']:.1f} bias {s['bias']:+.1f} sd {s['sd']:.1f} in5 {s['within5']:.0f}% in10 {s['within10']:.0f}% stance {s['stance_bias']:+.1f} lab peak {s['ref_peak']:.1f}")
json.dump(out,open(f'{W}/out_lab/summary_lab.json','w'),indent=1)
