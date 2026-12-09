import compat_runtime
import os,copy,pickle,json,sys
from pathlib import Path
from collections import deque
import numpy as np,torch
from mpi4py import MPI
from execute import config as base_config
from env_bridge import TwoSkillEnv
from wrench_adapter import ROOT
from policy_sequencing_agent import PolicySequencingAgent
from paper_rollout import PolicySequencingRolloutRunner
from robot_learning.utils.pytorch import sync_grads

P=json.loads((ROOT/'protocol.json').read_text())

def configure(method='tstar',seed=123,smoke=False,train=True):
 c=base_config('tstar',epochs=P['training']['epochs'],smoke=True,train=train)
 c.ps_ckpts=[str(ROOT/'data/insert_residual_initial.pt'),str(ROOT/'data/rotate_initial.pt')]
 c.ps_demo_paths=[str(ROOT/'data/insert_all.pkl'),str(ROOT/'data/rotate_all.pkl')]
 c.ps_use_tstar=method!='sequencing';c.ps_rl_algo='gail';c.ps_load_init_states=None
 c.ps_epochs=1 if smoke else P['training']['epochs'];c.ps_sub_policy_update_steps=1024*c.num_workers if smoke else P['training']['subpolicy_update_steps']
 c.max_global_step=c.ps_epochs*2*c.ps_sub_policy_update_steps
 c.q3_method=method;c.q3_seed=seed;c.seed=seed+c.rank;c.q3_residual_scale=P['residual_scale']
 c.log_dir=str(ROOT/('smoke' if smoke else 'training')/method/str(seed));c.record_dir=c.log_dir+'/video';c.demo_dir=c.log_dir+'/demo';c.run_name=method+'.'+str(seed)
 c.evaluate_interval=1;c.ckpt_interval=1 if smoke else 16;c.log_interval=1 if smoke else 16;c.record_video=False;c.num_eval=1
 return c

class ResidualEnv(TwoSkillEnv):
 def __init__(self,c):
  super().__init__(c);self.scale=c.q3_residual_scale;self.record_B=None;self.start_ob=None
 def reset(self):
  ob=super().reset();self.start_ob=copy.deepcopy(ob);return ob
 def step(self,action):
  phase=self.task.phase;ac=np.asarray(action['action'],dtype=float).copy()
  if phase==1:ac=np.clip(self.task.expert_action()+self.scale*ac,-1,1)
  ob,r,done,info=super().step({'action':ac})
  if phase==2 and done and self.record_B is not None:self.record_B(self.start_ob,bool(info['rotate_success']))
  return ob,r,done,info

class Q3Agent(PolicySequencingAgent):
 def __init__(self,*args):
  super().__init__(*args);c=self._config;warm=pickle.load((ROOT/'data/warm_buffers.pkl').open('rb'))
  self.terminal_obs[0].extend(warm['terminals'])
  self.initial_states[1].extend(warm['physical_states']);self.initial_state_dists[1].update(warm['physical_states'])
  if c.q3_method=='chain_only':self.initial_obs[1].clear()
  self.initial_obs[1].extend(warm['successful_starts'])
  if c.q3_method in ['tstar','chain_only']:
   arm='official_mixed_all_131' if c.q3_method=='tstar' else 'chain_all_131'
   model=torch.load('/cpfs/data/lintao/tstar_q2_discriminator_20261113/models/'+f'{arm}_f0_s{c.q3_seed}.pt',map_location='cpu',weights_only=False)
   self._discriminators[1].load_state_dict(model['discriminator'])
  if c.q3_method=='foresight_style':
   from robot_learning.networks.discriminator import Discriminator
   self.success_net=Discriminator(c,self._ob_space,mlp_dim=c.ps_discriminator_mlp_dim,activation=c.ps_discriminator_activation)
   model=torch.load(ROOT/'data'/f'success_predictor_{c.q3_seed}.pt',map_location='cpu',weights_only=False);self.success_net.load_state_dict(model['state_dict']);self.success_opt=torch.optim.Adam(self.success_net.parameters(),lr=c.ps_discriminator_lr)
   self.success_labels=deque(warm['labels'],maxlen=10000)
 def record_B_label(self,ob,success):
  if self._config.q3_method=='foresight_style':self.success_labels.append((ob['state'].copy(),float(success)))
 def predict_tstar_reward(self,ob,index):
  if self._config.q3_method!='foresight_style':return super().predict_tstar_reward(ob,index)
  assert index==1
  with torch.no_grad():return float(torch.sigmoid(self.success_net({'state':torch.as_tensor(self.normalize(ob)['state'],dtype=torch.float32)})).item())
 def train(self,index):
  if self._config.q3_method!='foresight_style':return super().train(index)
  if index>0:
   c=self._config
   for _ in range(c.rollout_length//c.batch_size//c.ps_discriminator_update_freq):
    ids=np.random.randint(len(self.success_labels),size=c.batch_size);batch=[self.success_labels[i] for i in ids]
    x=np.clip(np.stack([v[0] for v in batch]),-c.clip_range,c.clip_range);y=torch.tensor([v[1] for v in batch],dtype=torch.float32)
    logits=self.success_net({'state':torch.as_tensor(x,dtype=torch.float32)}).view(-1);loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,y);self.success_opt.zero_grad();loss.backward();sync_grads(self.success_net);self.success_opt.step();assert torch.isfinite(loss)
  return self._rl_agents[index].train()
 def state_dict(self):
  d=super().state_dict()
  if self._config.q3_method=='foresight_style':d.update(success_net=self.success_net.state_dict(),success_opt=self.success_opt.state_dict(),success_labels=list(self.success_labels))
  return d
 def load_state_dict(self,d):
  super().load_state_dict(d)
  if self._config.q3_method=='foresight_style' and 'success_net' in d:
   self.success_net.load_state_dict(d['success_net'])
   if self._config.is_train:self.success_opt.load_state_dict(d['success_opt']);self.success_labels=deque(d['success_labels'],maxlen=10000)

if __name__=='__main__':
 method=sys.argv[1];seed=int(sys.argv[2]);smoke=len(sys.argv)>3 and sys.argv[3]=='smoke';c=configure(method,seed,smoke)
 np.random.seed(c.seed);torch.manual_seed(c.seed)
 import wandb;wandb.init(mode='disabled')
 import robot_learning.trainer as base
 base.make_env=lambda name,config:ResidualEnv(config)
 from policy_sequencing_trainer import PolicySequencingTrainer
 class Q3Trainer(PolicySequencingTrainer):
  def _get_agent_by_name(self,algo):return Q3Agent if algo=='ps' else super()._get_agent_by_name(algo)
  def _get_runner_by_name(self,algo):return PolicySequencingRolloutRunner if algo=='ps' else super()._get_runner_by_name(algo)
 for path in [c.log_dir,c.record_dir,c.demo_dir]:Path(path).mkdir(parents=True,exist_ok=True)
 (Path(c.log_dir)/f'config_rank{c.rank}.json').write_text(json.dumps({k:str(v) if isinstance(v,torch.device) else v for k,v in vars(c).items()},indent=2)+'\n')
 t=Q3Trainer(c);t._env.record_B=t._agent.record_B_label;np.random.seed(c.seed);torch.manual_seed(c.seed);t.train()
