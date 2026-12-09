"""Frozen analysis rules, matched support and staged rollout allocations."""
from collections import Counter
import math
import json
import numpy as np
import engine as e

P=e.ROOT
C=e.CFG
# (persistent off-axis / pose criterion, stall duration in controls).
THRESHOLDS=[
 [(0.001,24),(0.002,36),(0.0035,48),(0.005,60)],
 [(0.008,24),(0.012,36),(0.017,48),(0.024,60)],
 [(0.0025,24),(0.003,36),(0.0035,48),(0.0038,60)],
]
AXES=[(0,1),(2,0),(2,5)]  # world-fixed nut axis is Z

def bystage(b,st):
    return [r for r in b['trace'] if r['stage']==st]
def anchor(b,st,param):
    z=bystage(b,st)
    if not z:return None
    eps,k=param
    geom=[]; progression=[]
    prev_held=False
    refgrip=None
    for r in z:
        held=r['fingers']>=2
        if st==0:
            if refgrip is None and held:refgrip=r['grip']
            geom.append(refgrip is not None and (not held or np.linalg.norm(r['grip']-refgrip)>eps))
            if prev_held and not held and r['tick']==b['result']['steps'] and 'dropped' in b['result']['reason']:
                return dict(tick=r['tick'],mode='measured_grip_loss')
            prev_held|=held
            grasp_target=r['wrench']+.08*r['wrench_R'][:,0]
            progression.append(float(r['wrench'][2]) if held else -float(np.linalg.norm(r['tcp']-grasp_target)))
        elif st==1:
            geom.append(r['xy']>eps and (r['gap']<.018 or (len(geom)>=24 and min(s['gap'] for s in z[max(0,len(geom)-24):len(geom)])<.018)))
            progression.append(-max(float(r['gap']),0.)-.5*float(r['xy']))
        else:
            geom.append(abs(r['axial'])>eps)
            progression.append(r['rotation_deg'])
    onsets=[]
    for j in range(5,len(geom)):
        if all(geom[j-5:j+1]):
            onsets.append(dict(tick=z[j-5]['tick'],mode='persistent_pose_deviation'));break
    for j in range(k,len(z)):
        window=progression[j-k:j+1]
        min_effect=.0006 if st!=2 else .8
        if max(window)-min(window)<min_effect:
            # A pause is only considered a stall after progress has started or a substantial initial window.
            if st==1 and min(r['gap'] for r in z[j-k:j+1])>.06:continue
            onsets.append(dict(tick=z[j-k]['tick'],mode='persistent_stall'));break
    if st==2 and b['result']['reason']=='rotate_lost_insertion':
        r=z[-1]
        if not r['insert']:onsets.append(dict(tick=r['tick'],mode='observed_loss_of_engagement'))
    return min(onsets,key=lambda a:a['tick']) if onsets else None

def calibrate(seeds):
    path=P/'failure_rules.json'
    if path.exists():return json.loads(path.read_text())
    bs=[e.bank(s) for s in seeds]
    out=[]
    for st in range(3):
        controls=[b for b in bs if e.NAMES[st] in b['result']['stage_steps']]
        rows=[]
        for param in THRESHOLDS[st]:
            n=sum(anchor(b,st,param) is not None for b in controls)
            rows.append(dict(params=param,n=n,total=len(controls),fp=n/len(controls) if controls else None))
        valid=[x for x in rows if x['total']>=5 and x['fp']<=C['maximum_success_anchor_false_positive']]
        out.append(dict(stage=st,selected=valid[0] if valid else None,tested=rows))
    e.jsonout(path,out)
    return out

def fixed_spread(seed,tick,phase,n):
    b=e.bank(seed);i=get(b,tick)
    import torch
    e.ref.e.P=e.MODELS[phase]
    # Render once per restored state, then sample different chunks from that identical observation.
    t=e.TASK;r=t.get_robot(b['pair'][1]-1);r.setup_position_control();t.reset(seed,b['pair'][1]-1)
    e.restore(r,i['snap'])
    cam=e.CAMS.get(b['pair'][1])
    if cam is None:
        cam=e.ref.camera(t);e.CAMS[b['pair'][1]]=cam
    obs=(e.ref.frames(cam,t),e.ref.state(r.data,r.model,e.ref.C))
    a=[i['chunk']]
    for j in range(n-1):
        torch.manual_seed(e.seed_at(seed,tick,811,j))
        a.append(e.ref.e.pred([obs]))
    return np.stack(a)

def get(b,tick):
    return next(v for v in b['decisions'] if v['snap']['ctx']['tick']==tick)

def ok(phase,r):
    return int(e.NAMES[phase] in r['stage_steps'])
def rngs(s,t,k,n):
    return [e.seed_at(s,t,k,j) for j in range(n)]
def result(r,st):
    return dict(full=int(r['success']),phase=ok(st,r),reason=r['reason'])
def diff_interval(d,seed=30483):
    x=np.asarray(d,dtype=float)
    rng=np.random.default_rng(seed)
    v=x[rng.integers(len(x),size=(3000,len(x)))].mean(axis=1)
    return dict(mean=float(x.mean()),ci=np.quantile(v,[.025,.975]).tolist(),n=len(x))
def chi2_survival(stat,dof):
    x=max(0.,stat/2)
    shape=dof/2
    a=.5 if dof%2 else 1.
    y=math.erfc(math.sqrt(x)) if dof%2 else math.exp(-x)
    while a<shape:
        y+=math.exp(-x)*x**a/math.gamma(a+1)
        a+=1.
    return min(1.,y)

def measure(a,z,dim):
    if not a or not z:return None
    if a['steps']!=z['steps']:return dict(matched_length=False,length=a['steps'],reference_length=z['steps'])
    result=dict(matched_length=True,length=a['steps'])
    for name in ('tcp','wrench'):
        p=np.asarray(a[name])-np.asarray(z[name])
        r=np.asarray(a[name+'_R'])@np.asarray(z[name+'_R']).T
        result[name+'_translation_mm']=(1000*p).tolist()
        result[name+'_rotation_deg']=e.rot_angle(r)
        result[name+'_axis_offset']=float(p[dim]) if dim<3 else float(np.arctan2(r[1,0],r[0,0]))
    return result

def qs(seed,tick,st):
    n=C['q_seeds_initial']
    b=e.bank(seed);i=get(b,tick)
    a=fixed_spread(seed,tick,st,32)
    seeds=rngs(seed,tick,121,n)
    zeros=[e.rollout(b['pair'],i['snap'],u,first=i['chunk'])[0] for u in seeds]
    axes=[];used=len(zeros)
    for dim in AXES[st]:
        # Mean cumulative actuator displacement over the six nominal command times.
        # For yaw this is the small-angle projection of the angular command, not actual motion.
        index=dim if dim<3 else 5
        clipped=np.clip(a[:,:,index],-.06 if dim<3 else -.65,.06 if dim<3 else .65)
        pos=np.cumsum(clipped,axis=1).mean(axis=1)
        low,center,high=np.quantile(pos[1:],[.1,.5,.9])
        step=max((high-low)/2,.00025 if dim<3 else np.deg2rad(.25))
        base=center-pos[0]
        six=base+np.linspace(-1,1,6)*step
        outside=base+np.array([-2.5,-1.75,1.75,2.5])*step
        design=np.sort(np.r_[0.,[v for v in np.r_[six,outside] if not np.isclose(v,0.,atol=1e-10,rtol=0)]])
        points=[]
        for delta in design:
            if delta==0.:rows=zeros
            else:
                rows=[e.rollout(b['pair'],i['snap'],u,first=i['chunk'],offset=(dim,float(delta)),targets=i['targets'])[0] for u in seeds]
                used+=len(rows)
            rr=[result(r,st) for r in rows]
            points.append(dict(command=float(delta),full_rate=float(np.mean([r['full'] for r in rr])),
                phase_rate=float(np.mean([r['phase'] for r in rr])), trials=rr, realized_endpoint=[
                    measure(v['first_metrics'],z['first_metrics'],dim) for v,z in zip(rows,zeros)],
                paired_full_vs_zero=diff_interval([int(v['success'])-int(z['success']) for v,z in zip(rows,zeros)]),
                first_block_lengths=[v['first_metrics']['steps'] for v in rows]))
        axes.append(dict(axis=dim,zero_projection=float(pos[0]),native_10_50_90=[float(low),float(center),float(high)],
                         zero_percentile=float(np.mean(pos[1:]<=pos[0])),points=points))
    M=np.zeros((n,8),dtype=np.int8);M[:,0]=[int(r['success']) for r in zeros]
    for j in range(1,C['candidates']):
        for k,u in enumerate(seeds):
            rr=e.rollout(b['pair'],i['snap'],u,first=a[j])[0]
            M[k,j]=int(rr['success']);used+=1
    K=M.shape[1];r=M.sum(axis=1);cl=M.sum(axis=0);ss=cl.sum()
    den=int(K*ss-(r*r).sum())
    Q=float((K-1)*(K*(cl*cl).sum()-ss*ss)/den) if den else 0.
    return used,dict(seed=seed,tick=tick,stage=st,seeds=seeds,axes=axes,candidate_matrix=M.tolist(),
        cochrans_q=Q,cochrans_q_p=chi2_survival(Q,K-1),chosen=int(np.argmax(cl)),
        screening_candidate_gain=float(np.max(cl)/n-M.mean()))
def confirm_candidate(q):
    seed,tick,st=[q[x] for x in ('seed','tick','stage')]
    b=e.bank(seed);i=get(b,tick);a=fixed_spread(seed,tick,st,32)
    ss=rngs(seed,tick,122,C['candidate_independent_seeds'])
    M=np.asarray([[int(e.rollout(b['pair'],i['snap'],u,first=a[j])[0]['success']) for j in range(C['candidates'])] for u in ss])
    g=diff_interval(M[:,q['chosen']]-M.mean(axis=1))
    return int(M.size),dict(seed=seed,tick=tick,stage=st,chosen=q['chosen'],independent_seeds=ss,
                           matrix=M.tolist(),selected_rate=float(M[:,q['chosen']].mean()),mean_candidates=float(M.mean()),paired_gain=g)
def axis_candidates(q):
    found=[]
    for ax in q['axes']:
        pts=ax['points'];mid=next(j for j,v in enumerate(pts) if v['command']==0.)
        for d in (-1,1):
            side=list(range(mid+d,len(pts) if d>0 else -1,d))
            peak=max(side,key=lambda j:pts[j]['paired_full_vs_zero']['mean'])
            effect=pts[peak]['paired_full_vs_zero']
            neigh=[j for j in side if abs(j-peak)==1 and pts[j]['paired_full_vs_zero']['mean']>0.]
            if effect['mean']>=C['required_q_gain'] and neigh:
                adj=max(neigh,key=lambda j:pts[j]['paired_full_vs_zero']['mean'])
                found.append((effect['mean'],ax['axis'],pts[peak]['command'],pts[adj]['command']))
    return sorted(found,reverse=True)
def confirm_axis(q):
    seed,tick,st=[q[x] for x in ('seed','tick','stage')]
    b=e.bank(seed);i=get(b,tick)
    _,dim,peak,adj=axis_candidates(q)[0]
    ss=rngs(seed,tick,123,C['q_seeds_max_confirmed'])
    matrix=np.asarray([[int(e.rollout(b['pair'],i['snap'],u,first=i['chunk'],
        offset=None if v==0 else (dim,v),targets=i['targets'])[0]['success']) for v in (0,peak,adj)] for u in ss])
    gain=[diff_interval(matrix[:,j]-matrix[:,0]) for j in (1,2)]
    return int(matrix.size),dict(seed=seed,tick=tick,stage=st,axis=dim,commands=[0,peak,adj],independent_seeds=ss,
         matrix=matrix.tolist(),peak_gain=gain[0],adjacent_gain=gain[1],
         positive=bool(gain[0]['mean']>=C['required_q_gain'] and gain[0]['ci'][0]>0 and gain[1]['mean']>0))

def bank_index(b,st):
    return [j for j,i in enumerate(b['decisions']) if i['snap']['ctx']['stage']==st]
def check_point(seed,tick,st):
    from orchestrate import check
    return check(seed,tick,st)
def reference_catalog(eva):
    out={s:[] for s in range(3)}
    for seed in eva:
        b=e.bank(seed)
        if not b['result']['success']:continue
        for st in range(3):
            ids=bank_index(b,st)
            for j in ids:
                c=b['decisions'][j]['snap']['ctx']
                out[st].append((seed,b['pair'][1],c['tick'],c['elapsed'],float(c['elapsed']/max(1,b['decisions'][ids[-1]]['snap']['ctx']['elapsed'])),st))
    return out
def nearest(cat,st,size,elapsed,fraction):
    pool=sorted(cat[st],key=lambda r:(abs(r[1]-size),abs(r[4]-fraction),abs(r[3]-elapsed),r[0]))
    out=[]
    for v in pool:
        if all(x[0]!=v[0] for x in out):out.append(v)
        if len(out)==3:break
    return out

def rec(seed,st,onset,cat,limit,stage_fp):
    b=e.bank(seed);size=b['pair'][1]
    poss=[j for j,i in enumerate(b['decisions']) if i['snap']['ctx']['tick']<onset['tick']
          and i['snap']['ctx']['stage'] in (st,st-1)]
    offsets=C['replay_offsets']
    intended={s:next((j for j in poss if b['decisions'][j]['snap']['ctx']['stage']==s),None)
                 for s in range(max(0,st-1),st+1)}
    ids=[poss[-k] for k in offsets if len(poss)>=k]
    ids=sorted(set(ids+[j for j in intended.values() if j is not None]),reverse=True)
    used=0;tested=[];audits={};refs={}; loaded={seed:b}
    def audit(s,t,phase):
        nonlocal used
        key=f'{s}/{t}'
        if key not in audits:
            n,report=check_point(s,t,phase);used+=n;audits[key]=report
        return audits[key]['pass_all']
    def call(s,t,u,keep=False):
        nonlocal used
        used+=1
        if s not in loaded:loaded[s]=e.bank(s)
        bank=loaded[s]
        i=get(bank,t)
        return e.rollout(bank['pair'],i['snap'],u,first=i['chunk'] if keep else None)[0]
    def record_stats(point):
        sam=np.asarray(point['paired_rows'],dtype=int)
        ref=np.array(point['matched_reference']['phase_outcomes'])
        if len(ref)==0 or ref.mean()==0:return dict(status='reference_inconclusive')
        recovery=float(sam[:,1].mean());normal=float(ref.mean())
        # Reference seeds are spread across histories. Bootstrap whole histories rather than treating
        # their trials as independent scenes, then resample trials within a sampled history.
        rng=np.random.default_rng(508)
        rr=sam[rng.integers(len(sam),size=(2500,len(sam))),1].mean(axis=1)
        ref_rows=point['matched_reference']['by_history']
        draw=[]
        for x in ref_rows:
            y=np.array(x['phase_outcomes'])
            draw.append(y[rng.integers(len(y),size=(2500,len(y)))].mean(axis=1))
        ds=np.stack(draw,axis=1)
        norms=np.take_along_axis(ds,rng.integers(len(draw),size=ds.shape),axis=1).mean(axis=1)
        gap=rr-C['recovery_fraction_of_reference']*norms
        iv=np.quantile(gap,[.025,.975]).tolist()
        return dict(status='above_reference_line' if iv[0]>0 else 'below_reference_line' if iv[1]<0 else 'uncertain',
             recovery=recovery,reference=normal,threshold=C['recovery_fraction_of_reference']*normal,
             gap_ci=iv,absolute_above_50pct=bool(recovery>=.5),
             first_block_resample_gain=diff_interval(sam[:,1]-sam[:,0]))
    def point(j):
        nonlocal used
        i=b['decisions'][j];c=i['snap']['ctx'];origin=c['stage'];tick=c['tick']
        ids0=bank_index(b,origin)
        frac=c['elapsed']/max(1,b['decisions'][ids0[-1]]['snap']['ctx']['elapsed'])
        normals=nearest(cat,origin,size,c['elapsed'],frac)
        n=C['replay_seeds_initial']
        projected=C['restore_repeats']*(len(normals)+1)+C['reference_seeds_total']+2*n
        if used+projected>limit:return None
        if not audit(seed,tick,origin):
            return dict(tick=tick,step_before_anchor=onset['tick']-tick,origin_stage=origin,status='audit_failed')
        history=[]
        nn=C['reference_seeds_total']
        for k,(rs,sz,rt,el,rfraction,phase) in enumerate(normals):
            if not audit(rs,rt,phase):continue
            key=(rs,rt)
            count=nn//len(normals)+(k<nn%len(normals))
            if key not in refs:
                us=rngs(rs,rt,501,count)
                refs[key]=[ok(st,call(rs,rt,u)) for u in us]
            history.append(dict(seed=rs,size=sz,tick=rt,elapsed=el,fraction=rfraction,phase_outcomes=refs[key]))
        raw_ref=[v for h in history for v in h['phase_outcomes']]
        out=dict(tick=tick,origin_stage=origin,elapsed=c['elapsed'],blocks_before_anchor=poss[-1]-j+1,
                 steps_before_anchor=onset['tick']-tick,matched_reference=dict(by_history=history,phase_outcomes=raw_ref),
                 paired_rows=[],full_paired_rows=[],rollout_seeds=[])
        def add(a,z):
            us=rngs(seed,tick,502,z)[a:]
            for u in us:
                keep=call(seed,tick,u,True);swap=call(seed,tick,u)
                out['paired_rows'].append([ok(st,keep),ok(st,swap)])
                out['full_paired_rows'].append([int(keep['success']),int(swap['success'])])
            out['rollout_seeds']+=us
        add(0,n)
        out['estimate']=record_stats(out)
        return out
    done=set()
    for j in ids:
        q=point(j)
        if q is None:break
        tested.append(q);done.add(j)
        if q.get('estimate',{}).get('status')=='above_reference_line':
            # Do not assume monotonic recovery. Keep a local midpoint if the bracket is wide.
            idx=ids.index(j)
            if idx and ids[idx-1]-j>1:
                mid=(ids[idx-1]+j)//2
                r=point(mid)
                if r is not None:tested.append(r);done.add(mid)
            break
    possible=[x for x in tested if x.get('estimate',{}).get('status') in ('above_reference_line','uncertain')]
    if possible:
        pp=min(possible,key=lambda q:q['steps_before_anchor'])
        target=C['replay_seeds_confirm']
        n=len(pp['paired_rows'])
        if used+2*(target-n)<=limit and target>n:
            i=get(b,pp['tick'])
            us=rngs(seed,pp['tick'],502,target)[n:]
            for u in us:
                keep=call(seed,pp['tick'],u,True);swap=call(seed,pp['tick'],u)
                pp['paired_rows'].append([ok(st,keep),ok(st,swap)])
                pp['full_paired_rows'].append([int(keep['success']),int(swap['success'])])
            pp['rollout_seeds']+=us;pp['estimate']=record_stats(pp)
    return used,dict(seed=seed,size=size,target_stage=st,anchor=onset,success_control_fp=stage_fp,
             origin_steps_planned=[b['decisions'][j]['snap']['ctx']['tick'] for j in ids],
             tested=tested,restore_checks=audits,reached_previous_stage=any(x['origin_stage']<st for x in tested),
             limit_rollouts=limit,used_rollouts=used)

def handoffs(cal,eva):
    out={}
    for first,second in ((0,1),(1,2)):
        native=[]
        f=e.NAMES[first];n=e.NAMES[second]
        for split,seeds in (('calibration',cal),('evaluation',eva)):
            for s in seeds:
                b=e.bank(s);r=b['result']
                if f not in r['stage_steps']:continue
                p=b['trace'][r['stage_steps'][f]-1]
                native.append(dict(seed=s,size=b['pair'][1],split=split,success=n in r['stage_steps'],
                    full=r['success'],grip=p['grip'],grip_R=p['grip_R'],axial=abs(p['axial'])*1000,
                    depth=-p['gap']*1000,tilt=p['tilt'],yaw=p['abs_yaw'],xy=p['xy']*1000))
        for x in native:
            control=[r for r in native if r['split']=='calibration' and r['size']==x['size']]
            if not control:control=[r for r in native if r['split']=='calibration']
            if not control:continue
            x['grip_shift_mm']=float(np.linalg.norm(x['grip']-np.median([q['grip'] for q in control],axis=0))*1000)
            refR=min(control,key=lambda q:np.linalg.norm(q['grip']-np.median([p['grip'] for p in control],axis=0)))['grip_R']
            x['grip_turn_deg']=e.rot_angle(refR.T@x['grip_R'])
        facets=('grip_shift_mm','grip_turn_deg') if first==0 else ('axial','tilt','yaw','xy','depth')
        stats={}
        for k in facets:
            cs=[q[k] for q in native if q['split']=='calibration' and k in q]
            if len(cs)<3:continue
            p=np.quantile(cs,[1/3,2/3])
            bins=[[],[],[]]
            for x in native:
                if x['split']=='evaluation' and k in x:bins[int(np.searchsorted(p,x[k],side='right'))].append(x)
            stats[k]=dict(calibration_tertiles=p.tolist(),evaluation_bins=[dict(n=len(g),success=sum(q['success'] for q in g),
                  rate=sum(q['success'] for q in g)/len(g) if g else None,
                  per_size={str(z):[sum(q['size']==z and q['success'] for q in g),sum(q['size']==z for q in g)] for z in range(1,6)}) for g in bins])
        out[f+'_'+n]=dict(metrics=stats,rows=[{k:v for k,v in q.items() if k not in ('grip','grip_R')} for q in native])
    e.jsonout(P/'handoff_quality.json',out)

def select_q(eva,assignments):
    out=[]
    for st in range(3):
        taken=set()
        for favored in (False,True):
            ids=[s for s in eva if (s in assignments[st] if not favored else e.bank(s)['result']['success'])]
            for s in sorted(ids,key=lambda s:e.seed_at(s,st,770)):
                if sum(k[2]==st for k in out)>=(C['target_states_per_stage']//2 if not favored else C['target_states_per_stage']):break
                if s in taken:continue
                b=e.bank(s);pts=[i for i in b['decisions'] if i['snap']['ctx']['stage']==st and len(i['targets'])==6]
                if not pts:continue
                j=0 if st==2 else len(pts)//3
                q=pts[j]['snap']['ctx'];out.append((s,q['tick'],st));taken.add(s)
    # Put each phase's first two states (one success and one failure if possible) in the front of the queue.
    inter=[]
    parts=[]
    for st in range(3):
        z=[a for a in out if a[2]==st]
        left=[a for a in z if a[0] in assignments[st]]
        right=[a for a in z if a[0] not in assignments[st]]
        order=[]
        for j in range(max(len(left),len(right),0)):
            if j<len(left):order.append(left[j])
            if j<len(right):order.append(right[j])
        parts.append(order)
    for j in range(max(map(len,parts))):
        inter.extend(l[j] for l in parts if len(l)>j)
    return inter

def joint_axes(q):
    """Optional local 3x3 diagnostic, distinct from directional confirmation."""
    seed,tick,st=[q[x] for x in ('seed','tick','stage')]
    b=e.bank(seed);i=get(b,tick)
    axes=[v['axis'] for v in q['axes']]
    scale=[max((v['native_10_50_90'][2]-v['native_10_50_90'][0])/4,
              .00025 if v['axis']<3 else np.deg2rad(.25)) for v in q['axes']]
    ss=rngs(seed,tick,701,C['q_seeds_initial'])
    cells=[]
    for x in (-1,0,1):
        for y in (-1,0,1):
            delta=np.array([x,y])*scale
            xyz=np.zeros(3);yaw=0.
            for dim,v in zip(axes,delta):
                if dim<3:xyz[dim]=v
                else:yaw=v
            targets=[(a+xyz,e.ref.shared.rz(yaw)@r) for a,r in i['targets']]
            vals=[int(e.rollout(b['pair'],i['snap'],u,first=i['chunk'],
                 offset=(0,0.) if x or y else None,targets=targets)[0]['success']) for u in ss]
            cells.append(dict(offsets=delta.tolist(),outcomes=vals,success=float(np.mean(vals))))
    return len(cells)*len(ss),dict(seed=seed,tick=tick,stage=st,axes=axes,cells=cells,seeds=ss)

def phase_checks(qbase,confs,recover,audit_stats):
    out={}
    for st in range(3):
        keys=[k for k,q in qbase.items() if q['stage']==st]
        cc=[confs[k+'_candidate_confirmation'] for k in keys if k+'_candidate_confirmation' in confs]
        dc=[confs[k+'_axis_confirmation'] for k in keys if k+'_axis_confirmation' in confs]
        candidate_hits=sum(x['paired_gain']['mean']>=C['required_q_gain'] for x in cc)
        interval=None
        if cc:
            rng=np.random.default_rng(11702)
            deltas=[]
            for row in cc:
                M=np.array(row['matrix'])
                v=M[:,row['chosen']]-M.mean(axis=1)
                deltas.append(v[rng.integers(len(v),size=(4000,len(v)))].mean(axis=1))
            B=np.array(deltas).T
            agg=np.take_along_axis(B,rng.integers(B.shape[1],size=B.shape),axis=1).mean(axis=1)
            interval=np.quantile(agg,[.025,.975]).tolist()
        states=len(keys);directions=sum(x['positive'] for x in dc)
        passing=[r for r in recover.values() if r['target_stage']==st and
                 any(x.get('estimate',{}).get('status')=='above_reference_line' for x in r['tested'])]
        cross=[r['seed'] for r in passing if not any(x['origin_stage']==st and
               x.get('estimate',{}).get('status')=='above_reference_line' for x in r['tested'])]
        out[st]=dict(q_states=states,candidate_confirmed_states=len(cc),independent_candidate_gain_ge_15pp=candidate_hits,
            candidate_confirmed_state_aggregate_bootstrap_95=interval,
            best_of_n_priority=bool(states and candidate_hits/states>=C['required_confirmed_state_fraction'] and interval and interval[0]>0),
            independent_direction_confirmations=len(dc),positive_direction_states=directions,
            gradient_diagnostic_priority=bool(states and directions/states>=C['required_confirmed_state_fraction']),
            recovery_above_reference_count=len(passing),only_upstream_recovery_among_tested=cross,
            recovery_audits=audit_stats[st])
    return out

def study(d,cal,eva,thresholds):
    d.status('heldout_anchor_validation',episodes=len(eva))
    handoffs(cal,eva)
    cat=reference_catalog(eva)
    failures=[[],[],[]]
    rule_stats=[];assignments=[set(),set(),set()]
    for st in range(3):
        rule=thresholds[st]['selected']
        succeeded=[s for s in eva if e.NAMES[st] in e.bank(s)['result']['stage_steps']]
        fl=[s for s in eva if e.bank(s)['result']['stage']==st and not e.bank(s)['result']['success']]
        assignments[st].update(fl)
        fp=None if rule is None or not succeeded else sum(anchor(e.bank(s),st,rule['params']) is not None for s in succeeded)/len(succeeded)
        rows=[]
        for s in fl:
            b=e.bank(s)
            onset=anchor(b,st,rule['params']) if rule is not None else None
            if fp is None or fp>C['maximum_success_anchor_false_positive']:
                if st==2 and b['result']['reason']=='rotate_lost_insertion':
                    onset=dict(tick=b['result']['steps'],mode='observed_loss_of_engagement_without_valid_early_anchor')
                else:onset=None
            rows.append(dict(seed=s,reason=b['result']['reason'],anchor=onset))
        failures[st]=[x for x in rows if x['anchor'] is not None and x['anchor']['tick']>1]
        rule_stats.append(dict(stage=st,heldout_successes=len(succeeded),heldout_anchor_false_positive=fp,
             selected_rule=rule,failed=rows,anchored=len(failures[st])))
    e.jsonout(P/'heldout_failure_anchors.json',rule_stats)
    sel=select_q(eva,assignments)
    verify=d.run(check_point,[(f'audit_{s}_{t}',(s,t,st),C['restore_repeats']) for s,t,st in sel])
    eligible=[]
    audit_summary={}
    for st in range(3):
        rows=[verify.get(f'audit_{s}_{t}',{}) for s,t,k in sel if k==st]
        share=sum(not q.get('pass_all',False) for q in rows)/len(rows) if rows else 1.
        audit_summary[st]=dict(checked=len(rows),excluded=sum(not q.get('pass_all',False) for q in rows),
                              exclusion_share=share,phase_pass=share<=C['maximum_excluded_share_per_stage'])
        if audit_summary[st]['phase_pass']:
            eligible.extend(x for x in sel if x[2]==st and verify.get(f'audit_{x[0]}_{x[1]}',{}).get('pass_all',False))
    e.jsonout(P/'formal_snapshot_audits.json',dict(phase=audit_summary,snapshots=list(verify.values())))
    perq=C['q_seeds_initial']*(21+C['candidates']-1)
    qjobs=[(f'q_{s}_{t}',(s,t,st),perq) for s,t,st in eligible]
    qpilot=[]
    for st in range(3):qpilot.extend([x for x in qjobs if x[1][2]==st][:C['pilot_states_per_stage']])
    d.status('q_slice_pilot',planned=len(qpilot))
    pilot=d.run(qs,qpilot)
    pilot_checks={}
    for st in range(3):
        rs=[q for q in pilot.values() if q['stage']==st]
        magnitudes=[]
        for q in rs:
            for ax in q['axes']:
                for pt in ax['points']:
                    if pt['command']==0:continue
                    magnitudes.extend(abs(m['tcp_axis_offset']) for m in pt['realized_endpoint'] if m and m['matched_length'])
        pilot_checks[st]=dict(states=len(rs),n_realized=len(magnitudes),observed_motion=bool(magnitudes and max(magnitudes)>1e-5))
    e.jsonout(P/'q_pilot_acceptance.json',pilot_checks)
    d.status('cross_stage_recovery',anchored=[len(x) for x in failures])
    recovery_jobs=[]
    for st in range(3):
        for x in sorted(failures[st],key=lambda x:e.seed_at(x['seed'],st,330))[:C['failure_episodes_per_stage']]:
            s=x['seed'];lim=260
            recovery_jobs.append((f'recovery_{s}_{st}',(s,st,x['anchor'],cat,lim,rule_stats[st]['heldout_anchor_false_positive']),lim))
    recover=d.run(rec,recovery_jobs)
    bad_recovery={}
    for st in range(3):
        observed=[r for r in recover.values() if r['target_stage']==st]
        checks=[a for r in observed for a in r['restore_checks'].values() if a['stage']==st]
        bad_recovery[st]=dict(traces=len(observed),snapshots=len(checks),excluded=sum(not x['pass_all'] for x in checks))
    d.status('formal_q_sweep',pilot_ready=len(pilot),planned=len(qjobs))
    qbase=d.run(qs,[j for j in qjobs if pilot_checks[j[1][2]]['observed_motion']])
    d.status('independent_candidate_and_peak_confirmation',q_states=len(qbase))
    candidates=[]
    directions=[]
    for k,q in qbase.items():
        if q['cochrans_q_p']<=.05 and q['screening_candidate_gain']>=.1:
            candidates.append((k+'_candidate_confirmation',(q,),C['candidates']*C['candidate_independent_seeds']))
        if axis_candidates(q):
            directions.append((k+'_axis_confirmation',(q,),3*C['q_seeds_max_confirmed']))
    # Balance stages up front; candidate and directional confirmations remain independent from screening.
    tasks=[]
    for f,g in zip(candidates,directions):tasks.extend(((confirm_candidate,f),(confirm_axis,g)))
    tasks.extend((confirm_candidate,z) for z in candidates[min(len(candidates),len(directions)):])
    tasks.extend((confirm_axis,z) for z in directions[min(len(candidates),len(directions)):])
    confs={}
    for fn,j in tasks:confs.update(d.run(fn,[j]))
    interact=[]
    for key,q in qbase.items():
        if q['cochrans_q_p']<=.05 and q['screening_candidate_gain']>=C['required_q_gain'] and not axis_candidates(q):
            interact.append((key+'_joint_axes',(q,),9*C['q_seeds_initial']))
    joint=d.run(joint_axes,interact[:2])
    widths=[]
    for key,q in qbase.items():
        for ax in q['axes']:
            y=[v['full_rate'] for v in ax['points']];x=[v['command'] for v in ax['points']]
            peak=int(np.argmax(y));lo=hi=peak;target=y[peak]-C['near_peak_probability_drop']
            while lo>0 and y[lo-1]>=target:lo-=1
            while hi+1<len(y) and y[hi+1]>=target:hi+=1
            proj=ax['zero_projection'];l,mid,r=ax['native_10_50_90'];final=proj+x[peak]
            relation='outside_native' if final<l or final>r else 'toward_center' if abs(final-mid)<abs(proj-mid) else 'inside_not_toward_center'
            widths.append(dict(state=key,axis=ax['axis'],peak=x[peak],near_peak_grid_width=x[hi]-x[lo],
                 lower=x[lo],upper=x[hi],censored=lo==0 or hi==len(x)-1,peak_native_relation=relation,
                 peak_validated=bool(confs.get(key+'_axis_confirmation',{}).get('axis')==ax['axis'] and
                     confs.get(key+'_axis_confirmation',{}).get('positive') and
                     np.isclose(confs[key+'_axis_confirmation']['commands'][1],x[peak]))))
    e.jsonout(P/'summary.json',dict(
        evaluation_episodes=len(eva),evaluation_success=sum(e.bank(s)['result']['success'] for s in eva),
        q_states=len(qbase),q_states_by_stage=Counter(q['stage'] for q in qbase.values()),
        recovery_trajectories_by_stage=bad_recovery,
        cross_stage_recovery_trajectories=sum(r['reached_previous_stage'] for r in recover.values()),
        runtime=d.ledger,total_rollout_cap=C['total_rollout_cap'],charged_rollouts=sum(d.ledger.values()),
        audits=audit_summary,q_shapes_descriptive=widths,
        candidate_confirmations=sum(k.endswith('_candidate_confirmation') for k in confs),
        direction_confirmations=sum(k.endswith('_axis_confirmation') for k in confs),
        omitted_budget_confirmations=len(tasks)-len(confs),omitted_recovery_trajectories=len(recovery_jobs)-len(recover),
        joint_axes_diagnostics=list(joint),phase_decisions=phase_checks(qbase,confs,recover,bad_recovery),
        scope='fixed physical parameters; stochastic frozen DP continuation; no critic trained'))
    d.status('complete',q_states=len(qbase),recovery_trajectories=len(recover),independent_confirmations=len(confs))
