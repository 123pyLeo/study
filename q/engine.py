"""Frozen three-stage native-Panda DP, with checkpoint-independent rollout branching."""
import io
import hashlib
import inspect
import json
import os
from pathlib import Path
import pickle
import platform
import sys
import numpy as np
import torch

CODE_DIR = Path(__file__).resolve().parent
WORKSPACE = Path(os.environ.get('DP_Q_WORKSPACE', '/oss/data')).expanduser().resolve()
ROOT = Path(os.environ.get('DP_Q_OUTPUT', WORKSPACE / 'dp_counterfactual_q_runs' / 'cpu_osmesa')).expanduser().resolve()
BASE = Path(os.environ.get('DP_Q_BENCHMARK_ROOT', WORKSPACE / 'wrench_dp_2048_ceiling')).expanduser().resolve()
sys.path.insert(0, str(BASE))
import eval_e2e_current as ref
from prep import R
from dp_eval_snapshot import load
from train_pair import model, np_device, schedulers
import mujoco as mj

CONFIG_PATH = Path(os.environ.get('DP_Q_CONFIG', CODE_DIR / 'config.json')).expanduser().resolve()
CFG = json.loads(CONFIG_PATH.read_text())
if CFG['run_backend'] != 'cpu-osmesa':
    raise ValueError('Only the CPU/OSMesa backend is implemented in this revision')
NAMES = tuple(CFG['stage_names'])
STATE = mj.mjtState.mjSTATE_INTEGRATION
MODELS = []
CAMS = {}
VERIFIED = []
TASK = None

def atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    tmp.write_bytes(data)
    tmp.replace(path)

def jsonout(path, obj):
    atomic(path,(json.dumps(obj,indent=2,allow_nan=False)+'\n').encode())

def provenance():
    """Pin all source files and the configuration before reusing any cached outputs."""
    hashes = {name: hashlib.sha256((CODE_DIR / name).read_bytes()).hexdigest()
              for name in ('engine.py', 'orchestrate.py', 'dp_q_branch_study.py')}
    hashes['config'] = hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest()
    hashes['frozen_evaluator'] = hashlib.sha256(Path(inspect.getfile(ref)).read_bytes()).hexdigest()
    hashes.update(backend=CFG['run_backend'], mujoco=mj.__version__, torch=torch.__version__,
                  architecture=platform.machine())
    p = ROOT / 'input_fingerprint.json'
    if p.exists() and json.loads(p.read_text()) != hashes:
        raise RuntimeError('The configured output contains another revision or runtime. Use a new DP_Q_OUTPUT.')
    elif not p.exists():
        if any((ROOT / name).exists() for name in ('bank', 'results', 'rollout_ledger.json')):
            raise RuntimeError('Legacy output has no fingerprint. Use a new DP_Q_OUTPUT.')
        jsonout(p, hashes)
    return hashes


def init():
    if MODELS:return
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    assert os.environ['MUJOCO_GL']=='osmesa'
    ref.e.METHOD,ref.e.np_device='dp',np_device
    _,ref.e.SCHEDULE=schedulers()
    ref.e.SCHEDULE.set_timesteps(ref.e.NFE,device='cpu')
    middle=R/'dp_ceiling/eval_ceiling_epoch0116_on_ceiling_20'
    dirs=[('grasp',50,BASE/'grasp/epoch0050.pt',BASE/'grasp/evaluation_epoch0050/summary.json'),
          ('move_insert',116,middle/'eval_weights/manifest.json',middle/'summary.json'),
          ('rotate',50,BASE/'rotate/epoch0050.pt',BASE/'rotate/evaluation_epoch0050/summary.json')]
    for name,epoch,path,summary in dirs:
        if path.name=='manifest.json': ck,sha=load(path)
        else:
            raw=path.read_bytes()
            sha=hashlib.sha256(raw).hexdigest()
            ck=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
            del raw
        assert (ck['method'],ck['policy_stage'],ck['epoch'])==('dp',name,epoch)
        assert json.loads(summary.read_text())['checkpoint_sha256']==sha
        p,_=model('dp','cpu')
        p.load_state_dict(ck['ema'])
        MODELS.append(p.eval().requires_grad_(False))
        VERIFIED.append(dict(stage=name,epoch=epoch,sha256=sha,path=str(path)))
    jsonout(ROOT/'runtime.json',dict(checkpoints=VERIFIED,torch=torch.__version__,mujoco=mj.__version__,
        layout=platform.machine(),deterministic=torch.are_deterministic_algorithms_enabled(),
        evaluator_sha256=hashlib.sha256(Path(inspect.getfile(ref)).read_bytes()).hexdigest()))

def after_fork():
    global TASK
    TASK=ref.RITPandaStandard(1).task
    torch.set_num_threads(1)

def physics(r):
    a=np.empty(mj.mj_stateSize(r.model,STATE))
    mj.mj_getState(r.model,r.data,a,STATE)
    return a

def rot_angle(r):
    return float(np.degrees(np.arccos(np.clip((np.trace(r)-1)/2,-1,1))))

def content(t,p,rot0):
    d=t.data
    o=d.site('tcp');w=d.body('wrench');n=d.body('nut')
    T=o.xmat.reshape(3,3);W=w.xmat.reshape(3,3);N=n.xmat.reshape(3,3)
    cfg=t.robot.config
    local=N.T@(w.xpos-n.xpos)
    O=W@ref.shared.rz(cfg.jaw_angle)
    rel=O.T@(n.xpos-w.xpos)
    gap=local[2]+min(t.robot.jaw_vertices@(N.T@W)[2])-cfg.nut_halfheight
    return dict(tcp=o.xpos.copy(),tcp_R=T.copy(),wrench=w.xpos.copy(),wrench_R=W.copy(),
                grip=T.T@(w.xpos-o.xpos),grip_R=T.T@W,
                nut_center=n.xpos.copy(),nut_R=N.copy(),xy=float(np.linalg.norm(local[:2])),
                axial=float(rel[2]),gap=float(gap),tilt=
                float(np.degrees(np.arccos(np.clip((N.T@W)[2,2],-1,1)))),
                abs_yaw=float(abs((np.degrees(np.arctan2((N.T@O)[1,0],(N.T@O)[0,0]))+30)%60-30)),
                fingers=int(p['fingers']),insert=bool(p['insert']),grasp=bool(p['grasp']),
                nut_angle=float(p['nut_angle']),rotation_deg=0. if rot0 is None else
                float(np.degrees(p['nut_angle']-rot0)))

def snapshot(r,ctx):
    grip=r.grasp_transform
    return dict(ctx=pickle.loads(pickle.dumps(ctx)),physics=physics(r),
                rng=torch.random.get_rng_state().numpy().copy(),
                gain=r.model.actuator_gainprm.copy(),bias=r.model.actuator_biasprm.copy(),
                grip=None if grip is None else tuple(q.copy() for q in grip),
                hold_q=r.hold_q.copy() if ctx['near'] else None)

def restore(r,s):
    r.model.actuator_gainprm[:]=s['gain'];r.model.actuator_biasprm[:]=s['bias']
    r.grasp_transform=None if s['grip'] is None else tuple(q.copy() for q in s['grip'])
    if s['hold_q'] is not None:r.hold_q=s['hold_q'].copy()
    mj.mj_setState(r.model,r.data,s['physics'],STATE)
    mj.mj_forward(r.model,r.data)
    torch.random.set_rng_state(torch.from_numpy(s['rng'].copy()))

def seed_at(*keys):
    return int(np.random.SeedSequence(keys).generate_state(1)[0])

def rollout(pair, snap=None, branch_seed=None, first=None, offset=None, targets=None, capture=False, audit=False):
    """At a decision boundary, replace only the next chunk. An optional offset shifts the
    original absolute TCP target path, without integrating a bias into relative actions."""
    global TASK
    if TASK is None:after_fork()
    seed,size=pair
    t=TASK;r=t.get_robot(size-1);r.setup_position_control();t.reset(seed,size-1);d=t.data
    if size not in CAMS:CAMS[size]=ref.camera(t)
    cam=CAMS[size]
    c=dict(tick=0,stage=0,elapsed=0,hold=0,near=False,last_gap=None,rotation_start=None,
           stage_steps={},draws=[0,0,0])
    if snap is None:torch.manual_seed(seed)
    else:
        restore(r,snap)
        c=pickle.loads(pickle.dumps(snap['ctx']))
    original_start=c['tick']
    stage_at_start=c['stage']
    from collections import deque
    queue=deque()
    decisions,trace,verify=[],[],[]
    last_geo=None
    first_metrics=None
    block_index=0
    def result(ok,reason):
        stages=c['stage_steps'].copy()
        return dict(seed=seed,size=size,success=ok,reason=reason,steps=c['tick'],stage=c['stage'],
                    stage_steps=stages,grasp='grasp' in stages,insert='insert' in stages,
                    final_rotation_deg=0. if last_geo is None else last_geo['rotation_deg'],
                    first_metrics=first_metrics)
    while c['tick']<sum(ref.BUDGET):
        stage=c['stage']
        if not queue:
            if snap is not None and block_index==1 and first_metrics is None:
                raise AssertionError('first block must be sealed')
            if capture:decisions.append(dict(snap=snapshot(r,c),chunk=None,targets=[]))
            ref.e.P=MODELS[stage]
            if branch_seed is not None:torch.manual_seed(seed_at(branch_seed,stage,c['draws'][stage],712))
            if block_index==0 and first is not None:chunk=np.asarray(first,np.float32)
            else:
                obs=(ref.frames(cam,t),ref.state(d,t.model,ref.C))
                chunk=ref.e.pred([obs])
            assert chunk.shape==(6,7) and np.isfinite(chunk).all()
            queue.extend(chunk)
            if capture:decisions[-1]['chunk']=chunk.copy()
            c['draws'][stage]+=1
            block_index+=1
            j=0
        c['tick']+=1;c['elapsed']+=1
        a=queue.popleft()
        tcp=d.site('tcp')
        xyz=tcp.xpos.copy()+np.clip(a[:3],-.06,.06)
        rot=ref.shared.exp_rotation(np.clip(a[3:6],-.65,.65))@tcp.xmat.reshape(3,3)
        if block_index==1 and offset is not None:
            assert targets is not None and len(targets)==6
            xyz,rot=(x.copy() for x in targets[j])
            dim,val=offset
            if dim<3:xyz[dim]+=val
            else:rot=ref.shared.rz(val)@rot
        if capture:decisions[-1]['targets'].append((xyz.copy(),rot.copy()))
        j+=1
        if stage>0 and not c['near']:
            w=d.body('wrench');n=d.body('nut');N=n.xmat.reshape(3,3);W=w.xmat.reshape(3,3)
            local=N.T@(w.xpos-n.xpos)
            gap=local[2]+min(r.jaw_vertices@(N.T@W)[2])-r.config.nut_halfheight
            if ref.e.contact_control_ready(local,gap,c['last_gap']):
                c['near']=True;r.enable_impedance()
            c['last_gap']=gap
        if c['near']:
            off,rel=r.grasp_transform
            tool_R=rot@rel.T
            r.impedance(xyz-tool_R@off,tool_R)
            err=0.
        else:
            err=r.move(xyz,rot,.64 if stage>0 else float(np.clip(a[6],.35,.65)),.05)
        p=t.predicates()
        last_geo=content(t,p,c['rotation_start'])
        if capture:trace.append(dict(tick=c['tick'],stage=stage,block=block_index-1,**last_geo))
        if audit:verify.append((c['tick'],stage,a.copy(),d.qpos.copy(),d.qvel.copy(),last_geo['insert'],last_geo['grasp']))
        reason=None;ok=False
        if not np.isfinite(d.qpos).all() or p['head'][2]<.035 or err>.08:
            reason=NAMES[stage]+'_unsafe_or_dropped'
        elif stage==2:
            if not p['insert']:reason='rotate_lost_insertion'
            elif last_geo['rotation_deg']>=60.:
                c['stage_steps']['rotate']=c['tick'];reason='rotated_60_degrees';ok=True
        else:
            key=NAMES[stage]
            c['hold']=c['hold']+1 if p[key] else 0
            if c['hold']>=3:
                c['stage_steps'][key]=c['tick']
                if stage==1:c['rotation_start']=p['nut_angle']
                c['stage']+=1;c['elapsed']=0;c['hold']=0
                queue.clear()
                if branch_seed is None:torch.manual_seed(seed)
        if reason is None and c['elapsed']>=ref.BUDGET[c['stage']]:reason=NAMES[c['stage']]+'_timeout'
        if block_index==1 and (not queue or reason is not None) and snap is not None:
            first_metrics={k:last_geo[k].tolist() for k in ('tcp','tcp_R','wrench','wrench_R')}
            first_metrics.update(steps=c['tick']-original_start,stage=stage_at_start,
                                 ends_early=c['tick']-original_start<6,ended_episode=reason is not None)
        if reason is not None:return result(ok,reason),decisions,trace,verify
    return result(False,'full_timeout'),decisions,trace,verify

def collect(pair):
    p=ROOT/'bank'/f'{pair[0]}.pkl'
    if p.exists():
        result=pickle.loads(p.read_bytes())['result']
        assert (result['seed'],result['size'])==tuple(pair)
        return result
    result,decisions,trace,verify=rollout(pair,capture=True,audit=True)
    atomic(p,pickle.dumps(dict(pair=pair,result=result,decisions=decisions,trace=trace,verify=verify),protocol=5))
    return result

def bank(seed):
    return pickle.loads((ROOT/'bank'/f'{seed}.pkl').read_bytes())
