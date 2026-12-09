"""Persistent end-to-end runner. No new weights or DLC timeout."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
import time
import numpy as np
import engine as e

P=e.ROOT
C=e.CFG
LEDGER=P/'rollout_ledger.json'
class Driver:
    def __init__(self,pool):
        self.pool=pool
        self.ledger=json.loads(LEDGER.read_text()) if LEDGER.exists() else {}
    def status(self,stage,**x):
        out=dict(phase=stage,time=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
                 counted_or_reserved=sum(self.ledger.values()),cap=C['total_rollout_cap'],**x)
        e.jsonout(P/'progress.json',out);print(out,flush=True)
    def run(self,fn,jobs):
        """A cached job can be reused, but interrupted reservations remain counted."""
        results={}
        for st in range(0,len(jobs),C['workers']):
            futures={}
            for key,args,max_n in jobs[st:st+C['workers']]:
                path=P/'results'/f'{key}.json'
                if path.is_file():
                    results[key]=json.loads(path.read_text())['value'];continue
                if sum(self.ledger.values())+max_n>C['total_rollout_cap']:continue
                version=sum(k.startswith(key+'@') for k in self.ledger)
                tag=f'{key}@{version}'
                self.ledger[tag]=max_n
                e.jsonout(LEDGER,self.ledger)
                f=self.pool.submit(fn,*args)
                futures[f]=(tag,key,path,max_n)
            for f in as_completed(futures):
                tag,key,path,max_n=futures[f]
                used,value=f.result()
                assert 0<=used<=max_n
                e.jsonout(path,dict(used=used,value=value))
                self.ledger[tag]=used
                e.jsonout(LEDGER,self.ledger)
                results[key]=value
        return results

def collect(seed):
    return (1,e.collect((seed,1+(seed-C['seed_start'])%5)))
def check(seed, tick, phase=None):
    b=e.bank(seed)
    ix=next(d for d in b['decisions'] if d['snap']['ctx']['tick']==tick)
    old=[i for i in b['verify'] if i[0]>tick]
    reasons=[]; maxerror=dict(action=0.,qpos=0.,qvel=0.)
    for _ in range(C['restore_repeats']):
        result,_,_,rows=e.rollout(b['pair'],snap=ix['snap'],audit=True)
        fields=('success','reason','steps','stage_steps')
        checks=len(rows)==len(old) and all(result[k]==b['result'][k] for k in fields)
        for a,z in zip(rows,old):
            checks=checks and a[:2]==z[:2] and a[5:]==z[5:]
            for j,k in [(2,'action'),(3,'qpos'),(4,'qvel')]:
                err=float(np.max(np.abs(a[j]-z[j])))
                maxerror[k]=max(maxerror[k],err)
                checks=checks and np.isfinite(err) and err<=C['restore_atol']
        reasons.append(bool(checks))
    return (C['restore_repeats'],dict(seed=seed,tick=tick,stage=ix['snap']['ctx']['stage'],
                 pass_all=all(reasons),passes=reasons,max_abs=maxerror))
def evaluator_parity(seed):
    b=e.bank(seed)
    e.ref.init()
    r=e.ref.run(b['pair'],specialists=e.MODELS)
    keys=('success','reason','steps','stage_steps','final_rotation_deg')
    return 1,dict(seed=seed,match=all(r[k]==b['result'][k] for k in keys),original=r,
                  instrumented={k:b['result'][k] for k in keys})

def main():
    e.provenance()
    e.init()
    with ProcessPoolExecutor(C['workers'],mp_context=mp.get_context('fork'),initializer=e.after_fork) as pool:
        d=Driver(pool)
        start=C['seed_start']
        cal=list(range(start,start+C['calibration_episodes']))
        pilot=cal[:8]
        d.status('collecting_snapshot_acceptance_bank',episodes=len(pilot))
        d.run(collect,[(f'bank_{s}',(s,),1) for s in pilot])
        sel=[]
        for st in range(3):
            eligible=[]
            for seed in pilot:
                b=e.bank(seed)
                avail=[x for x in b['decisions'] if x['snap']['ctx']['stage']==st and len(x['targets'])==6]
                if avail:eligible.append((seed,avail[len(avail)//3]['snap']['ctx']['tick']))
            if len(eligible)<2:
                for s in cal[8:]:
                    d.run(collect,[(f'bank_{s}',(s,),1)])
                    b=e.bank(s)
                    avail=[x for x in b['decisions'] if x['snap']['ctx']['stage']==st and len(x['targets'])==6]
                    if avail:eligible.append((s,avail[len(avail)//3]['snap']['ctx']['tick']))
                    if len(eligible)==2:break
            assert len(eligible)>=2
            sel.extend((s,t,st) for s,t in eligible[:2])
        d.status('snapshot_acceptance',states=sel)
        parity=d.run(evaluator_parity,[(f'evaluator_parity_{s}',(s,),1) for s in pilot[:2]])
        checks=d.run(check,[(f'audit_{s}_{t}',(s,t,st),C['restore_repeats']) for s,t,st in sel])
        report=dict(states=list(checks.values()),evaluator_parity=list(parity.values()),
                    passed=len(checks)==6 and all(v['pass_all'] for v in checks.values()) and
                    len(parity)==2 and all(v['match'] for v in parity.values()))
        e.jsonout(P/'snapshot_acceptance.json',report)
        if not report['passed']:
            d.status('snapshot_acceptance_failed');raise RuntimeError('snapshot restore or evaluator parity failed')
        d.status('calibration_bank',accepted_snapshots=6,episodes=len(cal))
        d.run(collect,[(f'bank_{s}',(s,),1) for s in cal])
        from dp_q_branch_study import calibrate, study
        thresholds=calibrate(cal)
        evstart=cal[-1]+1
        eva=[]
        for high in range(C['initial_evaluation_episodes'],C['max_evaluation_episodes']+1,C['bank_increment']):
            batch=list(range(evstart+len(eva),evstart+high))
            d.status('heldout_bank',episodes_ready=len(eva),target=high)
            d.run(collect,[(f'bank_{s}',(s,),1) for s in batch])
            eva.extend(batch)
            counts=Counter(e.bank(s)['result']['stage'] for s in eva if not e.bank(s)['result']['success'])
            if all(counts[i]>=C['failure_episodes_per_stage'] for i in range(3)):break
        study(d,cal,eva,thresholds)
if __name__=='__main__':
    try:main()
    except BaseException as ex:
        if not (P/'progress.json').exists() or json.loads((P/'progress.json').read_text())['phase']!='snapshot_acceptance_failed':
            e.jsonout(P/'error.json',dict(error=repr(ex)))
        raise
