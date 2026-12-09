import os,sys,json
from pathlib import Path
import compat_runtime,numpy as np,torch
from q3_runtime import configure,ResidualEnv
from policy_sequencing_agent import PolicySequencingAgent
from policy_sequencing_trainer import PolicySequencingTrainer
from paper_rollout import PolicySequencingRolloutRunner
O=Path('/cpfs/data/lintao/tstar_natural_official_init_20261118');seed=int(sys.argv[1]);smoke=len(sys.argv)>2 and sys.argv[2]=='smoke';c=configure('tstar',seed,smoke=smoke,train=True);c.log_dir=str(O/('smoke' if smoke else 'training')/'tstar'/str(seed));c.record_dir=c.log_dir+'/video';c.demo_dir=c.log_dir+'/demo';c.run_name='natural_original_init.'+str(seed);c.ps_load_init_states=None
for p in [c.log_dir,c.record_dir,c.demo_dir]:Path(p).mkdir(parents=True,exist_ok=True)
import wandb;wandb.init(mode='disabled')
import robot_learning.trainer as base
base.make_env=lambda name,config:ResidualEnv(config)
class NativeTrainer(PolicySequencingTrainer):
 def _get_agent_by_name(self,name):return PolicySequencingAgent if name=='ps' else super()._get_agent_by_name(name)
 def _get_runner_by_name(self,name):return PolicySequencingRolloutRunner if name=='ps' else super()._get_runner_by_name(name)
np.random.seed(c.seed);torch.manual_seed(c.seed);t=NativeTrainer(c);assert type(t._agent) is PolicySequencingAgent
initial={'JobMaxRunningTimeMinutes':0,'seed':seed,'rank':c.rank,'agent_class':type(t._agent).__module__+'.'+type(t._agent).__name__,'initial_positive_buffers':[len(z) for z in t._agent.initial_obs],'initial_negative_buffers':[len(z) for z in t._agent.terminal_obs],'demo_initial_buffers':[len(a._dataset.initial_obs) for a in t._agent._rl_agents],'demo_terminal_buffers':[len(a._dataset.terminal_obs) for a in t._agent._rl_agents],'external_replay_prefill':False,'discriminator_warm_weights':False,'sampling_reweighting':False}
assert initial['initial_positive_buffers']==initial['demo_initial_buffers'];assert initial['initial_negative_buffers']==initial['demo_terminal_buffers']
(Path(c.log_dir)/f'initial_buffers_rank{c.rank}.json').write_text(json.dumps(initial,indent=2));(Path(c.log_dir)/f'config_rank{c.rank}.json').write_text(json.dumps({k:str(v) if isinstance(v,torch.device) else v for k,v in vars(c).items()},indent=2));np.random.seed(c.seed);torch.manual_seed(c.seed);t.train()
