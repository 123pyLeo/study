from pathlib import Path
from types import SimpleNamespace
import json,csv,math,hashlib,importlib.util
import numpy as np,torch
O=Path('/cpfs/data/lintao/tstar_natural_official_init_20261118');S=[123,456,789];N=200;K=30;torch.set_num_threads(1)
spec=importlib.util.spec_from_file_location('source_utils','/cpfs/data/lintao/tstar_density_inversion_20261116/source_network_utils.py');u=importlib.util.module_from_spec(spec);spec.loader.exec_module(u)
class Net(torch.nn.Module):
 def __init__(self):super().__init__();self.fc=u.MLP(SimpleNamespace(policy_activation='tanh'),131,1,[256,256],torch.tanh)
 def forward(self,x):return self.fc(x).view(-1)
def atomic(p,x):
 p=Path(p);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False));t.replace(p)
def rank(x):
 _,idx,c=np.unique(x,return_inverse=True,return_counts=True);end=np.cumsum(c);return ((end-c+1+end)/2)[idx]
def rho(a,b):
 if len(a)<3 or np.unique(a).size<2 or np.unique(b).size<2:return None
 return float(np.corrcoef(rank(a),rank(b))[0,1])
def fisher_greater(ka,kb,n=15):
 total=ka+kb;lo=max(0,total-n);hi=min(n,total);den=math.comb(2*n,total);return sum(math.comb(n,j)*math.comb(n,total-j)/den for j in range(max(ka,lo),hi+1))
def paired_greater(a,b):
 a=np.asarray(a,dtype=bool);b=np.asarray(b,dtype=bool);up=int((a&~b).sum());down=int((~a&b).sum());n=up+down
 return up,down,sum(math.comb(n,k) for k in range(up,n+1))/(2**n) if n else 1.0
def validate_records(records):
 assert len(records)==N,('case_count',len(records),N)
 for i,r in enumerate(records):
  assert r['scenario']==i and r['variant']==i%5 and r['scene_seed']==700000+i
  trials=r['B_results']['own_B']['trials'];assert len(trials)==K,('trial_count',i,len(trials),K);assert all(z['seed']==430000000+i*100+j for j,z in enumerate(trials));assert sum(z['success'] for z in trials)==r['B_results']['own_B']['wins']
def metrics(d,q,valid,variant):
 use=np.flatnonzero(valid);rv=rho(d[use],q[use]);within=[];wrong=total=0
 for v in range(5):
  ix=np.flatnonzero(valid&(variant==v));rr=rho(d[ix],q[ix]);within.append(rr)
  if len(ix)>1:
   dq=q[ix,None]-q[None,ix];dd=d[ix,None]-d[None,ix];mask=np.triu(np.ones((len(ix),len(ix)),bool),1)&(dq!=0);wrong+=int(((dq*dd<0)&mask).sum());total+=int(mask.sum())
 return {'global_rho':rv,'within_variant_rho':within,'mean_within_variant_rho':float(np.mean([v for v in within if v is not None])) if any(v is not None for v in within) else None,'within_variant_wrong_order_pairs':wrong,'within_variant_unequal_q_pairs':total,'empirical_pair_discordance_rate':wrong/total if total else None}
def main():
 cfg=json.load(open(O/'protocol_locked_overnight.json'));assert cfg['evaluation']['natural_cases_per_seed']==N and cfg['evaluation']['stochastic_Rotate_repetitions_every_valid_state']==K
 allrows=[];seeds={};examples=[];DD=[];QQ=[];VV=[];proof=[]
 for seed in S:
  cp=O/'training/tstar'/str(seed)/'ckpt_00000262144.pt';c=torch.load(cp,weights_only=False,map_location='cpu');assert int(c['step'])==262144 and int(c['ps_epoch'])==2;a=c['agent'];assert all(torch.isfinite(z).all() for z in a['discriminators_state_dict'][1].values());n=Net();n.load_state_dict(a['discriminators_state_dict'][1]);n.eval()
  init=json.load(open(cp.parent/'initial_buffers_rank0.json'));assert init['agent_class']=='policy_sequencing_agent.PolicySequencingAgent' and not init['external_replay_prefill'] and not init['discriminator_warm_weights'] and not init['sampling_reweighting'];assert init['initial_positive_buffers']==init['demo_initial_buffers'] and init['initial_negative_buffers']==init['demo_terminal_buffers']
  rec=[json.load(open(O/'evaluation/tstar'/str(seed)/f'{i:03d}.json')) for i in range(N)];validate_records(rec);valid=np.array([r['insert_success'] for r in rec]);ids=np.flatnonzero(valid);d=np.full(N,np.nan);q=np.array([r['B_results']['own_B']['wins']/K for r in rec]);first=np.zeros(N);last=np.zeros(N)
  if len(ids):
   X=np.array([rec[i]['handoff_observation'] for i in ids],np.float32)
   with torch.no_grad():d[ids]=n(torch.tensor(np.clip(X,-10,10),dtype=torch.float32)).numpy()
  for i,r in enumerate(rec):
   assert r['checkpoint_sha256']==hashlib.sha256(cp.read_bytes()).hexdigest();trials=r['B_results']['own_B']['trials'];first[i]=sum(z['success'] for z in trials[:15])/15;last[i]=sum(z['success'] for z in trials[15:])/15
   allrows.append({'training_seed':seed,'scene_seed':700000+i,'scene_index':i,'variant':i%5,'Grasp_success':r['grasp_success'],'Insert_success':r['insert_success'],'D_raw':float(d[i]) if valid[i] else None,'Rotate_wins_30':r['B_results']['own_B']['wins'],'Rotate_q30':float(q[i]),'Rotate_q_first15':float(first[i]),'Rotate_q_last15':float(last[i]),'checkpoint_sha256':r['checkpoint_sha256']})
  variant=np.arange(N)%5;m=metrics(d,q,valid,variant);m.update({'total_scenes':N,'valid_natural_handoffs':int(valid.sum()),'upstream_failures':int((~valid).sum()),'chain_success':float(q.mean()),'Rotate_success_given_valid_handoff':float(q[valid].mean()) if valid.any() else None});seeds[str(seed)]=m;DD.append(d);QQ.append(q);VV.append(valid)
  # Representative pairs chosen only with D and first15 outcomes; the last15 are untouched confirmation.
  for v in range(5):
   ix=np.flatnonzero(valid&(variant==v));pairs=[]
   for ia in ix:
    for ib in ix:
     gap=first[ia]-first[ib]
     if gap>=.2-1e-9 and d[ia]<d[ib]-1e-5:pairs.append((gap*(d[ib]-d[ia]),int(ia),int(ib)))
   if pairs:
    pairs.sort(key=lambda z:(-z[0],z[1],z[2]));_,ia,ib=pairs[0];ka=int(round(last[ia]*15));kb=int(round(last[ib]*15));up,down,paired_p=paired_greater([z['success'] for z in rec[ia]['B_results']['own_B']['trials'][15:]],[z['success'] for z in rec[ib]['B_results']['own_B']['trials'][15:]]);examples.append({'training_seed':seed,'variant':v,'scene_A':700000+ia,'scene_B':700000+ib,'D_A':float(d[ia]),'D_B':float(d[ib]),'first15_wins_A':int(round(first[ia]*15)),'first15_wins_B':int(round(first[ib]*15)),'last15_wins_A':ka,'last15_wins_B':kb,'full30_wins_A':int(round(q[ia]*30)),'full30_wins_B':int(round(q[ib]*30)),'independent_q_gap':float(last[ia]-last[ib]),'paired_A_only_wins':up,'paired_B_only_wins':down,'paired_exact_one_sided_p':paired_p,'fisher_one_sided_p_secondary':fisher_greater(ka,kb)})
  proof.append({'seed':seed,'positive_buffer_final':len(a['initial_obs'][1]),'negative_buffer_final':len(a['terminal_obs'][0]),'initialization':init,'same_checkpoint_for_D_and_B':True})
 # Uncertainty resamples physical scenes within each size stratum and training seeds; never treat pair counts as independent trials.
 rng=np.random.default_rng(18112028);boot=[];var=np.arange(N)%5
 for b in range(2000):
  si=rng.integers(3,size=3);idx=np.concatenate([rng.choice(np.flatnonzero(var==v),40,replace=True) for v in range(5)]);vals=[]
  for s in si:
   mm=metrics(DD[s][idx],QQ[s][idx],VV[s][idx],var[idx]);z=mm['mean_within_variant_rho']
   if z is not None:vals.append(z)
  if vals:boot.append(float(np.mean(vals)))
 threshold=.05/max(1,len(examples))
 for ex in examples:ex['confirmed_after_Bonferroni']=ex['paired_exact_one_sided_p']<threshold
 summary={'seeds':3,'scenes_per_seed':200,'Rotate_trials_per_state':30,'total_scene_seed_cases':600,'valid_handoffs':sum(v['valid_natural_handoffs'] for v in seeds.values()),'mean_chain_success':float(np.mean([v['chain_success'] for v in seeds.values()])),'mean_within_variant_rho':float(np.mean([v['mean_within_variant_rho'] for v in seeds.values() if v['mean_within_variant_rho'] is not None])) if any(v['mean_within_variant_rho'] is not None for v in seeds.values()) else None,'within_rho_CI95_scene_seed_bootstrap':np.quantile(boot,[.025,.975]).tolist() if boot else None,'example_pairs_selected_first15':len(examples),'example_pairs_positive_last15':sum(z['independent_q_gap']>0 for z in examples),'example_pairs_confirmed_Bonferroni':sum(z['confirmed_after_Bonferroni'] for z in examples),'confirmation_p_threshold':threshold,'confirmation_test':'paired exact binomial on last15 common-RNG discordant outcomes; Bonferroni across examples'}
 atomic(O/'results.json',{'JobMaxRunningTimeMinutes':0,'uniform_protocol':cfg['evaluation'],'summary':summary,'by_seed':seeds,'natural_pair_examples':examples,'buffer_provenance':proof,'source_context':'existing MuJoCo core-method transfer; stock demonstration-only TSTAR initialization and original sampling, original paper numerical benchmark not claimed'})
 with open(O/'main_results.csv','w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(allrows[0]));w.writeheader();w.writerows(allrows)
 with open(O/'natural_pairs.csv','w',newline='') as f:
  if examples:w=csv.DictWriter(f,fieldnames=list(examples[0]));w.writeheader();w.writerows(examples)
 config=['固定配置','问题：正常运行TSTAR时，是否自然出现实际成功率A>B而判别器评分D(A)<D(B)？','环境与边界：现有MuJoCo装配，Insert→Rotate。','初始化：原始PolicySequencingAgent，仅示范Buffer初始化；没有9倍采样、正样本替换、历史Buffer预填或判别器暖启动。','训练：种子123/456/789；每种子4MPI进程、262144步、2轮交替；LSGAN及官方GP10。','评测：所有种子共用700000—700199这200个物理场景；每个有效交接状态执行30次随机Rotate。上游失败仍计入200场景任务分母。','统计：排序按完整自然交接状态报告；尺寸内相关单独计算。每状态前15次发现例子、后15次独立确认；例子不替代全200场景统计。','资料：原49.48%属于此前评分器比较，原表保持原样。今晚结果回答正常训练的自然排序问题。'];(O/'protocol_zh.txt').write_text('\n'.join(config))
 lines=['正常TSTAR流程自然错排核验：晨间汇报','', '一、要回答什么','在未人为改变采样分布的训练过程中，D是否把更容易成功的交接状态排低。','', '二、固定配置','每个场景先执行固定专家Grasp，再执行该种子正常训练的Insert，得到一个实际交接状态；从该状态执行同一检查点的Rotate。','同一200场景×3训练种子；每个自然有效交接状态均有30次下游执行。使用原Agent与仅示范初始化，采样代码保持原样。','', '三、完整评测结果','整链成功率＝全部200场景中的Rotate成功总次数÷6000；Insert失败的场景计0。D为判别器原始分数，单独列在状态对中。','种子 | 自然交接状态数/200 | 整链成功率 | 同尺寸跨场景排序相关均值 | 同尺寸经验错排比例']
 for s,m in seeds.items():lines.append(f"{s} | {m['valid_natural_handoffs']}/200 | {100*m['chain_success']:.2f}% | {m['mean_within_variant_rho']} | {m['empirical_pair_discordance_rate']}")
 lines+=['','四、真实错排例子与独立确认',f"前15次选出{len(examples)}对例子；后15次仍为A成功率高于B的有{summary['example_pairs_positive_last15']}对；多重校正确认{summary['example_pairs_confirmed_Bonferroni']}对。"]
 for e in examples:lines.append(f"seed{e['training_seed']}，A场景{e['scene_A']}、B场景{e['scene_B']}：D(A)={e['D_A']:.5f}<D(B)={e['D_B']:.5f}；后15次A成功{e['last15_wins_A']}次、B成功{e['last15_wins_B']}次；合计30次A={e['full30_wins_A']}、B={e['full30_wins_B']}；校正确认={e['confirmed_after_Bonferroni']}。")
 lines+=['','五、直接发现']
 if summary['example_pairs_confirmed_Bonferroni']>0:lines.append('未加人为采样干预的正常TSTAR运行中，出现了经独立执行确认的D与成功率排序相反。')
 else:lines.append(f"独立确认结果为{summary['example_pairs_confirmed_Bonferroni']}对达到预定多重校正标准；按上述完整评测和所有例子报告，不换设置寻找阳性结果。")
 lines+=['','六、给导师的汇报顺序','先说明原方法按成功起点训练D；再给出固定配置与全200场景结果；最后用同一检查点下的真实状态对说明评分与实测成功率是否相反。','', '检查表：训练、200场景评测、同状态30次执行、来源与初始化审计、完整结果CSV和全部例子CSV均已输出。']
 (O/'morning_report.txt').write_text('\n'.join(lines));(O/'汇报摘要.txt').write_text('\n'.join(lines))
 atomic(O/'verification.json',{'JobMaxRunningTimeMinutes':0,'complete':True,'sampling_unchanged':True,'stock_demonstration_only_initialization':True,'no_historical_buffer_prefill':True,'no_discriminator_warmstart':True,'all3seeds_training_evaluation_complete':True,'same200scenes':True,'K30_every_valid_state':True,'full_population_analysis':True,'split_half_independent_check':True,'Feishu_not_modified':True,'all_expected_outputs_present':all((O/x).exists() for x in ['morning_report.txt','protocol_zh.txt','main_results.csv','natural_pairs.csv','results.json'])});print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':main()
