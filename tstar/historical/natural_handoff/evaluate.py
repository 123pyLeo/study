import compat_runtime
import copy,json,pickle,hashlib,os,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing as mp
import numpy as np,torch
from wrench_adapter import AuditedTask
ROOT=Path('/cpfs/data/lintao/tstar_natural_official_init_20261118')
import importlib.util
_loader_spec=importlib.util.spec_from_file_location('tstar_policy_loader','/root/.cache/tstar_q3_residual_native_20261113/src/evaluate.py')
_loader=importlib.util.module_from_spec(_loader_spec)
_loader_spec.loader.exec_module(_loader)
load_gail=_loader.load_gail
from q3_runtime import P
TASK=None;ACTORS={}
def atomic(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');t.replace(p)
def init():
 global TASK
 torch.set_num_threads(1);TASK=AuditedTask()
def prefix(i):
 dest=ROOT/'evaluation_prefixes'/f'{i:03d}.pkl'
 if dest.exists():return i
 TASK.reset(seed=700000+i,variant=i%5)
 for t in range(160):
  _,_,done,trunc,info=TASK.step(TASK.expert_action(),auto_transition=True)
  if done or trunc or info['local_success']:break
 result={'id':i,'seed':700000+i,'variant':i%5,'grasp_success':bool(info['local_success']),'state':TASK.save_state() if info['local_success'] else None}
 dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(pickle.dumps(result,protocol=5));return i
def actor(path,index,skill):
 key=(path,index,skill)
 if key not in ACTORS:ACTORS[key]=load_gail(path,skill,index=index)
 return ACTORS[key]
def b_run(policy,state,seed,stochastic):
 torch.manual_seed(seed);np.random.seed(seed);ob=TASK.restore_state(state,phase=2)
 for t in range(200):
  ac,_=policy.act({'state':ob},is_train=stochastic);ob,_,done,trunc,info=TASK.step(ac['action'],auto_transition=False)
  if done or trunc or info['local_success']:break
 return {'seed':seed,'success':bool(info['local_success'] and not info['unsafe']),'steps':t+1,'numerical_failure':bool(info['unsafe'])}
def evaluate_case(case):
 method,seed,i,path,digest=case;dest=ROOT/'evaluation'/method/str(seed)/f'{i:03d}.json'
 if dest.exists():
  r=json.loads(dest.read_text());assert r['checkpoint_sha256']==digest;return r
 pre=pickle.load((ROOT/'evaluation_prefixes'/f'{i:03d}.pkl').open('rb'));base=method=='independent';a=actor(path,None if base else 0,'insert');result={'method':method,'training_seed':seed,'scenario':i,'scene_seed':pre['seed'],'variant':pre['variant'],'grasp_success':pre['grasp_success'],'insert_success':False,'checkpoint':path,'checkpoint_sha256':digest,'B_results':{}}
 names=['original_B0'] if base else ['own_B']
 if pre['grasp_success']:
  ob=TASK.restore_state(pre['state'],phase=1)
  for t in range(200):
   ac,_=a.act({'state':ob},is_train=False);physical=np.clip(TASK.expert_action()+P['residual_scale']*ac['action'],-1,1);ob,_,done,trunc,info=TASK.step(physical,auto_transition=True)
   if done or trunc or info['local_success']:break
  result['insert_success']=bool(info['local_success'] and not info['unsafe']);result['A_steps']=t+1
 if result['insert_success']:
  state=TASK.save_state();ob=TASK.restore_state(state,phase=2);state=TASK.save_state();result['handoff_insert_valid']=bool(TASK.predicates()['insert']);result['handoff_observation']=ob.tolist()
  for name in names:
   b=actor(str(ROOT/'data/rotate_initial.pt'),None,'rotate') if name=='original_B0' else actor(path,1,'rotate')
   trials=[b_run(b,state,430000000+i*100+j,True) for j in range(30)];det=b_run(b,state,431000000+i,False);result['B_results'][name]={'trials':trials,'wins':sum(x['success'] for x in trials),'deterministic':det}
 else:
  for name in names:result['B_results'][name]={'trials':[{'seed':430000000+i*100+j,'success':False,'steps':0,'upstream_failed':True} for j in range(30)],'wins':0,'deterministic':{'success':False,'upstream_failed':True}}
 atomic(dest,result);return result
def checkpoint(method,seed):
 if method=='independent':p=ROOT/'data/insert_residual_initial.pt'
 else:
  p=sorted((ROOT/'training'/method/str(seed)).glob('ckpt_*.pt'))[-1];d=torch.load(p,map_location='cpu',weights_only=False);assert d['step']==262144 and d['ps_epoch']==2
 return str(p),hashlib.sha256(p.read_bytes()).hexdigest()
def main(mode,seed=123):
 if mode=='prepare':
  with ProcessPoolExecutor(max_workers=16,mp_context=mp.get_context('spawn'),initializer=init) as pool:list(pool.map(prefix,range(200)))
  rows=[pickle.load((ROOT/'evaluation_prefixes'/f'{i:03d}.pkl').open('rb')) for i in range(200)];atomic(ROOT/'evaluation_prefixes/manifest.json',{'JobMaxRunningTimeMinutes':0,'cases':200,'grasp_successes':sum(x['grasp_success'] for x in rows),'all_failures_retained':True,'seeds':list(range(700000,700200))});return
 methods=['independent'] if mode=='baseline' else ['tstar'];cases=[]
 for method in methods:
  p,h=checkpoint(method,seed)
  for i in range(200):cases.append((method,0 if method=='independent' else seed,i,p,h))
 with ProcessPoolExecutor(max_workers=8,mp_context=mp.get_context('spawn'),initializer=init) as pool:
  fs=[pool.submit(evaluate_case,c) for c in cases];finished=0
  for f in as_completed(fs):f.result();finished+=1;atomic(ROOT/'evaluation'/f'progress_{mode}_{seed}.json',{'JobMaxRunningTimeMinutes':0,'finished':finished,'total':len(cases)})
 atomic(ROOT/'evaluation'/f'complete_{mode}_{seed}.json',{'JobMaxRunningTimeMinutes':0,'complete':True,'cases':len(cases)})
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else 123)
