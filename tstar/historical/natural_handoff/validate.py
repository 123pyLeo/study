from pathlib import Path
import json,hashlib,ast
O=Path('/cpfs/data/lintao/tstar_natural_official_init_20261118')
v=json.load(open(O/'verification.json'));assert all(v[k] for k in ['complete','sampling_unchanged','stock_demonstration_only_initialization','no_historical_buffer_prefill','same200scenes','K30_every_valid_state','all_expected_outputs_present'])
r=json.load(open(O/'results.json'));assert r['summary']['total_scene_seed_cases']==600 and r['summary']['scenes_per_seed']==200 and r['summary']['Rotate_trials_per_state']==30
lock=json.load(open(O/'overnight_lock.json'))
for path,expected in lock['sha256'].items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==expected,('configuration_drift',path)
def method(path,name):
 c=next(x for x in ast.parse(Path(path).read_text()).body if isinstance(x,ast.ClassDef) and x.name=='PolicySequencingAgent');return ast.dump(next(x for x in c.body if isinstance(x,ast.FunctionDef) and x.name==name),include_attributes=False)
for name in ['__init__','train','_update_discriminator']:assert method('/oss/data/skill-chaining/policy_sequencing_agent.py',name)==method('/root/.cache/tstar_q3_residual_native_20261113/src/policy_sequencing_agent.py',name),name
v['configuration_lock_verified']=True;v['original_Agent_initializer_sampler_loss_AST_verified']=True;(O/'verification.json').write_text(json.dumps(v,indent=2));print('Uniform200x30 and original-Agent code and configuration-lock verification passed.')
