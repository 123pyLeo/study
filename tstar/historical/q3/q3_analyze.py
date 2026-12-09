import json,pickle,sys,datetime,csv
from pathlib import Path
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from wrench_adapter import ROOT
from q3_runtime import P
seed_limit=int(sys.argv[1]) if len(sys.argv)>1 else 3;seeds=P['seeds'][:seed_limit];methods=P['methods'];N=100
base=[json.loads((ROOT/'evaluation/independent/0'/f'{i:03d}.json').read_text()) for i in range(N)];b=np.array([x['B_results']['original_B0']['wins']/10 for x in base]);data={};summary={}
for m in methods:
 rows=[[json.loads((ROOT/'evaluation'/m/str(s)/f'{i:03d}.json').read_text()) for i in range(N)] for s in seeds];own=np.array([[r['B_results']['own_B']['wins']/10 for r in rr] for rr in rows]);frozen=np.array([[r['B_results']['original_B0']['wins']/10 for r in rr] for rr in rows]);insert=np.array([[r['insert_success'] for r in rr] for rr in rows]);data[m]={'own':own,'frozen':frozen};summary[m]={'whole_chain_SR':float(own.mean()),'with_original_B0_SR':float(frozen.mean()),'Insert_SR':float(insert.mean()),'whole_chain_SR_by_training_seed':{str(s):float(own[j].mean()) for j,s in enumerate(seeds)},'own_B_deterministic_SR':float(np.mean([r['B_results']['own_B']['deterministic']['success'] for rr in rows for r in rr]))}
rng=np.random.default_rng(730001);boot={m:[] for m in methods};delta={m:[] for m in methods if m!='sequencing'};fixed_delta={m:[] for m in methods if m!='sequencing'};vsbase={m:[] for m in methods}
for _ in range(2000):
 si=rng.integers(len(seeds),size=len(seeds));idx=rng.integers(N,size=N);v={m:float(data[m]['own'][np.ix_(si,idx)].mean()) for m in methods};ff={m:float(data[m]['frozen'][np.ix_(si,idx)].mean()) for m in methods}
 for m in methods:
  boot[m].append(v[m]);vsbase[m].append(v[m]-float(b[idx].mean()))
  if m!='sequencing':delta[m].append(v[m]-v['sequencing']);fixed_delta[m].append(ff[m]-ff['sequencing'])
for m in methods:
 summary[m]['whole_chain_95CI_crossed_seed_scenario_bootstrap']=np.quantile(boot[m],[.025,.975]).tolist();summary[m]['delta_vs_independent_A0_B0']=summary[m]['whole_chain_SR']-float(b.mean());summary[m]['delta_vs_independent_95CI']=np.quantile(vsbase[m],[.025,.975]).tolist()
 if m!='sequencing':summary[m]['delta_vs_sequencing']=summary[m]['whole_chain_SR']-summary['sequencing']['whole_chain_SR'];summary[m]['delta_vs_sequencing_95CI']=np.quantile(delta[m],[.025,.975]).tolist();summary[m]['delta_vs_sequencing_fixed_B0_95CI']=np.quantile(fixed_delta[m],[.025,.975]).tolist()
result={'JobMaxRunningTimeMinutes':0,'stage':'pilot_seed_complete' if len(seeds)==1 else 'Q3_all_seeds_complete','training_seeds':seeds,'scenarios':100,'B_stochastic_trials_per_scenario':10,'independent_expert_A0_B0_SR':float(b.mean()),'methods':summary,'controls':'native alternating GAIL/PPO; all methods same initial A/B, base residual interface, training budget and warm data; own_B and B0 crossed evaluation','scope':'assembly transfer and Foresight-style probability reward; no original-paper numerical reproduction','uncertainty':'crossed resampling of training seeds and shared scenario blocks, retaining each case10 B trials; one-seed pilot does not estimate training-seed variability'}
path=ROOT/f'results_{len(seeds)}seed.json';path.write_text(json.dumps(result,indent=2)+'\n');(ROOT/f'REPORT_{len(seeds)}seed.txt').write_text('Q3 整链任务成功率对照\n'+json.dumps(result,ensure_ascii=False,indent=2)+'\n')
plt.rcParams.update({'font.size':10,'pdf.fonttype':42});fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained');labels=['Independent A0+B0']+methods;vals=[float(b.mean())]+[summary[m]['whole_chain_SR'] for m in methods];ax.bar(range(5),vals,color=['#777777','#0072B2','#009E73','#D55E00','#CC79A7']);ax.set_xticks(range(5),labels,rotation=15,ha='right');ax.set(ylim=(0,1),ylabel='Whole-chain success fraction',title=f'Q3: {len(seeds)} training seed(s),100 paired scenarios,10 B trials/case')
for i,m in enumerate(methods,1):lo,hi=summary[m]['whole_chain_95CI_crossed_seed_scenario_bootstrap'];ax.vlines(i,lo,hi,color='black',linewidth=1.3)
for ext in ['png','pdf']:fig.savefig(ROOT/f'Q3_success_{len(seeds)}seed.{ext}',dpi=200,facecolor='white')
plt.close(fig);(ROOT/f'analysis_complete_{len(seeds)}seed.json').write_text(json.dumps({'JobMaxRunningTimeMinutes':0,'complete':True,'results':str(path),'training_seeds':seeds},indent=2)+'\n');print(json.dumps(result),flush=True)
