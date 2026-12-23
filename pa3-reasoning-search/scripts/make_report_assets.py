"""Derive every report metric and deterministic vector figure from frozen outputs."""
from __future__ import annotations
import csv, json, math, random, subprocess, sys
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from src.generation import compute_majority_vote
from src.search import aggregate_path_score, select_best_path
OUT=ROOT/'outputs'
PLOTS_ONLY='--plots-only' in sys.argv
records=[json.loads(x) for x in (OUT/'per_problem.jsonl').read_text(encoding='utf8').splitlines() if x.strip()]
summary=json.loads((OUT/'results_summary.json').read_text()); curve=json.loads((OUT/'sc_scaling_curve.json').read_text())
ablation=json.loads((OUT/'aggregation_ablation.json').read_text()); bonus=json.loads((OUT/'bonus_logprob.json').read_text())
judge_token_summary=json.loads((OUT/'judge_token_summary.json').read_text())
prompt_health=json.loads((OUT/'prompt_health_final.json').read_text())
run_provenance=json.loads((OUT/'run_provenance.json').read_text())
audit=list(csv.DictReader((OUT/'judge_audit_sheet.csv').open(encoding='utf-8-sig'))); truth=[r['ground_truth_answer'] for r in records]
keys=['greedy','sc5','sc15','prm_min','prm_product','prm_step_penalty_2']
pred={k:[r['predictions'][k].get('answer') if isinstance(r['predictions'][k],dict) else r['predictions'][k] for r in records] for k in keys}
def ci(x): x=sorted(x); return [x[24],x[974]]
def paired(a,b):
 d={'both_correct':0,'prm_win':0,'baseline_win':0,'both_wrong':0}
 for x,y,t in zip(a,b,truth):
  ca,cb=x==t,y==t; d['both_correct' if ca and cb else 'prm_win' if ca else 'baseline_win' if cb else 'both_wrong']+=1
 return d
def details(pool,strategy,lam):
 eligible=[c for c in pool if c.get('answer') is not None] or pool
 scores=[aggregate_path_score(c.get('step_scores',[]),strategy,lam) for c in eligible]; mx=max(scores)
 tied=[c for c,s in zip(eligible,scores) if math.isclose(s,mx,abs_tol=1e-9)]
 real=select_best_path(pool,strategy,lam); idx=next(i for i,c in enumerate(pool) if c.get('completion')==real.get('completion'))
 return {'first_answer':tied[0].get('answer'),'real_answer':real.get('answer'),'real_index':idx,'tie_size':len(tied)}

# Deterministic paired percentile bootstrap.
rng=random.Random(5326); boots={k:[] for k in keys}; scboots={n:[] for n in range(1,16)}
pairs=[(p,b) for p in keys[3:] for b in ('sc5','sc15')]; diffs={p:[] for p in pairs}; d10=[]; d11_product=[]
for _ in range(1000):
 idx=[rng.randrange(50) for _ in range(50)]; acc={k:100*sum(pred[k][i]==truth[i] for i in idx)/50 for k in keys}
 for k in keys: boots[k].append(acc[k])
 sca={}
 for n in range(1,16):
  ans=[compute_majority_vote([c['answer'] for c in records[i]['candidates'][:n]]) for i in idx]
  sca[n]=100*sum(a==truth[i] for a,i in zip(ans,idx))/50; scboots[n].append(sca[n])
 for p in pairs: diffs[p].append(acc[p[0]]-acc[p[1]])
 d10.append(acc['prm_min']-sca[10])
 d11_product.append(acc['prm_product']-sca[11])
accuracy_ci={k:ci(v) for k,v in boots.items()}; sc_ci={str(n):ci(v) for n,v in scboots.items()}

# A1: first-tied, filter-then-vote, and SC-5 are distinct baselines.
specs=[('min','min',2.),('product','product',2.),('step_penalty_0','step_penalty',0.),('step_penalty_05','step_penalty',.5),('step_penalty_2','step_penalty',2.)]
selection={}; indices={}
for label,strategy,lam in specs:
 ds=[details(r['candidates'][:5],strategy,lam) for r in records]; real=[d['real_answer'] for d in ds]; first=[d['first_answer'] for d in ds]
 def comp(base): return {'different':sum(x!=y for x,y in zip(real,base)),**paired(real,base)}
 sizes=[d['tie_size'] for d in ds]
 selection[label]={'real_vs_first_tied':comp(first),'real_vs_sc5':comp(pred['sc5']),'mean_tied_set_size':sum(sizes)/50,
  'tied_set_size_distribution':{str(k):v for k,v in sorted(Counter(sizes).items())},'tie_rate_percent':2*sum(x>1 for x in sizes)}
 indices[label]=[d['real_index'] for d in ds]
allvalid=sum(all(min(c['step_scores'])==1 for c in r['candidates'][:5]) for r in records)
selection['min'].update(all_five_all_valid_count=allvalid,all_five_all_valid_percent=2*allvalid)
selection['lambda_05_vs_2_identical_count']=sum(a==b for a,b in zip(indices['step_penalty_05'],indices['step_penalty_2']))

# Run-specific lambda diagnostics: selected candidate, tied set, and full ordering
# are deliberately distinguished.
def lambda_state(pool, lam):
 scored=[(i,c,aggregate_path_score(c.get('step_scores',[]),'step_penalty',lam)) for i,c in enumerate(pool)]
 has_answer=any(c.get('answer') is not None for _,c,_ in scored)
 eligible=[x for x in scored if not has_answer or x[1].get('answer') is not None]
 mx=max(x[2] for x in eligible); tied=[x for x in eligible if math.isclose(x[2],mx,rel_tol=0,abs_tol=1e-9)]
 vote=compute_majority_vote([x[1].get('answer') for x in tied])
 chosen=next((x for x in tied if x[1].get('answer')==vote),tied[0]) if vote is not None else tied[0]
 order=tuple(i for i,_,_ in sorted(eligible,key=lambda x:(-x[2],x[0])))
 return {'candidate':chosen[0],'answer':chosen[1].get('answer'),'tied':tuple(x[0] for x in tied),'order':order,
         'eligible':eligible}
lambda_rows=[]; crossovers=[]
for r in records:
 pool=r['candidates'][:5]; a=lambda_state(pool,.5); b=lambda_state(pool,2.)
 all_valid=any(c.get('step_scores') and all(s==1 for s in c['step_scores']) for _,c,_ in a['eligible'])
 lambda_rows.append({'id':r['id'],'all_valid':all_valid,'same_candidate':a['candidate']==b['candidate'],
  'same_answer':a['answer']==b['answer'],'same_tied':a['tied']==b['tied'],'same_order':a['order']==b['order']})
 for ai in range(len(a['eligible'])):
  for bi in range(ai+1,len(a['eligible'])):
   ia,ca,_=a['eligible'][ai]; ib,cb,_=a['eligible'][bi]; sa=ca.get('step_scores',[]); sb=cb.get('step_scores',[])
   if not sa or not sb: continue
   ea=sum(s==-1 for s in sa); eb=sum(s==-1 for s in sb)
   if ea==eb: continue
   crossing=(2*eb/len(sb)-2*ea/len(sa))/(ea-eb)
   if .5<crossing<2: crossovers.append({'problem_id':r['id'],'candidate_a':ia,'candidate_b':ib,'lambda':crossing})
selection['lambda_run_analysis']={'eligible_all_valid_problems':sum(x['all_valid'] for x in lambda_rows),
 'no_eligible_all_valid_problems':sum(not x['all_valid'] for x in lambda_rows),
 'same_candidate_count':sum(x['same_candidate'] for x in lambda_rows),'same_answer_count':sum(x['same_answer'] for x in lambda_rows),
 'same_tied_set_count':sum(x['same_tied'] for x in lambda_rows),'same_full_order_count':sum(x['same_order'] for x in lambda_rows),
 'ranking_changed_winner_same_count':sum(x['same_candidate'] and not x['same_order'] for x in lambda_rows),
 'empty_step_candidates':sum(not c.get('step_scores') for r in records for c in r['candidates'][:5]),'crossovers':crossovers}

# A2: product length bias.
pl=[]; ml=[]; al=[]; strict=loss_sc=short_sc=loss_min=short_min=0
for r in records:
 pool=r['candidates'][:5]; pc=pool[r['predictions']['prm_product']['candidate_index']]; mc=pool[r['predictions']['prm_min']['candidate_index']]
 pl.append(len(pc['steps'])); ml.append(len(mc['steps'])); al += [len(c['steps']) for c in pool]
 vl=[len(c['steps']) for c in pool if min(c['step_scores'])==1]
 strict += bool(min(pc['step_scores'])==1 and vl.count(len(pc['steps']))==1 and len(pc['steps'])==min(vl))
 maj=[len(c['steps']) for c in pool if c['answer']==r['predictions']['sc5']]
 pgood=r['predictions']['prm_product']['answer']==r['ground_truth_answer']; sgood=r['predictions']['sc5']==r['ground_truth_answer']; mgood=r['predictions']['prm_min']['answer']==r['ground_truth_answer']
 if sgood and not pgood: loss_sc+=1; short_sc+=bool(maj and len(pc['steps'])<min(maj))
 if mgood and not pgood: loss_min+=1; short_min+=bool(maj and len(pc['steps'])<min(maj))
product={'mean_selected_steps_product':sum(pl)/50,'mean_selected_steps_min':sum(ml)/50,'mean_steps_all_candidates':sum(al)/len(al),
 'strictly_shortest_all_valid_count':strict,'strictly_shortest_all_valid_percent':2*strict,'product_losses_to_sc5':loss_sc,
 'losses_shorter_than_sc5_answer_paths':short_sc,'product_losses_to_min':loss_min,'losses_shorter_than_min_majority_paths':short_min}

# A3: audit and exact frozen examples.
audit_complete=len(audit)>=30 and all(x['human_label'] in {'VALID','INVALID'} for x in audit)
tp=sum(x['judge_verdict']=='INVALID' and x['human_label']=='INVALID' for x in audit); fp=sum(x['judge_verdict']=='INVALID' and x['human_label']=='VALID' for x in audit)
tn=sum(x['judge_verdict']=='VALID' and x['human_label']=='VALID' for x in audit); fn=sum(x['judge_verdict']=='VALID' and x['human_label']=='INVALID' for x in audit)
judged=[(s,st) for r in records for c in r['candidates'][:5] for s,st in zip(c['step_scores'],c['steps'])]; gsteps=[s for r in records for s in r['greedy']['steps']]
aud={'complete':audit_complete,'n':len(audit),'tp':tp,'fp':fp,'tn':tn,'fn':fn,
 'precision_percent':100*tp/(tp+fp) if tp+fp else None,'recall_percent':100*tp/(tp+fn) if tp+fn else None,
 'specificity_percent':100*tn/(tn+fp) if tn+fp else None,'npv_percent':100*tn/(tn+fn) if tn+fn else None,'population_invalid':sum(s==-1 for s,_ in judged),'population_steps':len(judged),
 'population_invalid_percent':100*sum(s==-1 for s,_ in judged)/len(judged),'reasoning_judged_steps':sum(st.lstrip().startswith('Reasoning') for _,st in judged),
 'reasoning_greedy_steps':sum(st.lstrip().startswith('Reasoning') for st in gsteps)}
aud['disagreement_rows']=[x for x in audit if x['judge_verdict']!=x['human_label']]
shared=[]
for r in records:
 for answer,count in Counter(c['answer'] for c in r['candidates'][:5] if c['answer'] is not None).items():
  if count>=3 and answer!=r['ground_truth_answer']:
   shared.append({'problem_id':r['id'],'answer':answer,'count':count,'truth':r['ground_truth_answer'],
    'answers':[c['answer'] for c in r['candidates'][:5]],'scores':[c['step_scores'] for c in r['candidates'][:5]],
    'matching_steps':[c['steps'] for c in r['candidates'][:5] if c['answer']==answer],'predictions':r['predictions']})
outside_record=next(r for r in records if r['id']=='gsm8k_test_32'); outside_candidate=outside_record['candidates'][4]; outside_step=3
false_acceptance={'problem_id':outside_record['id'],'candidate_idx':4,'step_idx':outside_step+1,
 'question':outside_record['question'],'preceding_steps':' || '.join(outside_candidate['steps'][:outside_step]),
 'current_step':outside_candidate['steps'][outside_step],'judge_verdict':'VALID',
 'judge_rationale':outside_candidate['rationales'][outside_step],
 'source':'purposefully selected from frozen pool; outside the 30-step stratified audit',
 'analysis':'The current arithmetic is false: (80 + 100 + 100) / 3 = 93.33..., not 100.'}
false_rejection=next((x for x in audit if x['judge_verdict']=='INVALID' and x['human_label']=='VALID'),None)
failures={'false_positive':false_acceptance,'false_negative':false_rejection,
 'shared_case':shared[0] if shared else None,'majority_wrong_shared_cases':shared}

# A4: compliance and oracle ceiling.
s0=[r['candidates'][0] for r in records]; sampled=[c for r in records for c in r['candidates']]; parse0=[c for c in s0 if c['answer'] is not None]; cap=[c for c in sampled if c['num_tokens']>=512]
o5=sum(any(c['answer']==r['ground_truth_answer'] for c in r['candidates'][:5]) for r in records); o15=sum(any(c['answer']==r['ground_truth_answer'] for c in r['candidates']) for r in records)
fmt={'greedy_parse_failures':sum(r['greedy']['answer'] is None for r in records),'sample0_parse_failures':sum(c['answer'] is None for c in s0),
 'sampled_parse_failures':sum(c['answer'] is None for c in sampled),'sampled_total':len(sampled),
 'sample0_parseable_accuracy_percent':100*sum(c['answer']==r['ground_truth_answer'] for c,r in zip(s0,records) if c['answer'] is not None)/len(parse0),
 'token_cap_value':512,'token_cap_count':len(cap),'token_cap_without_final_answer':sum('Final Answer:' not in c['completion'] for c in cap),
 'oracle5_count':o5,'oracle15_count':o15,'oracle5_percent':2*o5,'oracle15_percent':2*o15,
 'prm_min_gap_capture_percent':100*(summary[3]['Accuracy (%)']-summary[1]['Accuracy (%)'])/(2*o5-summary[1]['Accuracy (%)'])}

# A6: compute asymmetry; never download a tokenizer.
jc=summary[3]['Judge Calls']; gc=summary[3]['Generation Calls']; gt=summary[3]['Avg Gen Tokens / Problem']*50; jt=summary[3]['Avg Judge Tokens / Problem']*50
js=sum(r['stage_metrics']['judge_seconds'] for r in records); gs=sum(r['stage_metrics']['sample5_seconds'] for r in records); greedy_tokens=sum(r['greedy']['generated_tokens'] for r in records); budget=10*greedy_tokens
feasible=[x for x in curve if 50*x['Avg Gen Tokens / Problem']<=budget]
compute={'generator_output_tokens_per_call':gt/gc,'judge_output_tokens_per_call':jt/jc,'judge_seconds':js,'sample5_seconds':gs,
 'judge_seconds_per_call':js/jc,'generator_seconds_per_call':gs/gc,'judge_time_share_percent_of_prm_inference':100*js/(js+gs),
 'greedy_total_tokens':greedy_tokens,'ten_x_greedy_budget':budget,'prm_total_output_tokens':gt+jt,'feasible_sc':feasible,
 'prm_min_vs_sc10_ci':ci(d10),'prm_product_vs_sc11_ci':ci(d11_product),'judge_input_tokens_measured':True,
 'total_judge_input_tokens':judge_token_summary['total_judge_input_tokens'],
 'mean_judge_input_tokens_per_step':judge_token_summary['mean_judge_input_tokens_per_step'],
 'mean_judge_input_tokens_per_problem':judge_token_summary['mean_judge_input_tokens_per_problem'],
 'mean_input_tokens_by_step_position':judge_token_summary['mean_input_tokens_by_one_based_step_position'],
 'prm_fits_ten_x_budget':gt+jt<=budget,
 'prm_output_vs_greedy_ratio':(gt+jt)/greedy_tokens,
 'prm_wall_time_vs_sc5_ratio':summary[4]['Total Time (s)']/summary[1]['Total Time (s)'],
 'prm_calls_vs_sc5_ratio':summary[4]['Total LLM Calls']/summary[1]['Total LLM Calls'],
 'judge_input_note':'Measured with the exact chat-templated judge inputs; input tokens remain separate from required output-token accounting.'}

# A9: probability saturation and IDs preserved in output.
probs=[p for r in records for c in r['candidates'][:5] for p in c.get('step_probs',[])]; first=records[0]['candidates'][0]
ban={'step_probabilities':len(probs),'extreme_probability_count':sum(p>.99 or p<.01 for p in probs),
 'extreme_probability_percent':100*sum(p>.99 or p<.01 for p in probs)/len(probs),'valid_token_ids':first.get('valid_token_ids'),'invalid_token_ids':first.get('invalid_token_ids')}

# Candidate-level separation for the optional Section 3 diagnostic.
correct_paths=[]; incorrect_paths=[]
for r in records:
 for c in r['candidates'][:5]:
  target=correct_paths if c.get('answer')==r['ground_truth_answer'] else incorrect_paths
  target.append(aggregate_path_score(c.get('step_scores',[]),'min',2.0)==1.0)
path_separation={'correct_paths':len(correct_paths),'incorrect_paths':len(incorrect_paths),
 'correct_all_valid_count':sum(correct_paths),'incorrect_all_valid_count':sum(incorrect_paths),
 'correct_all_valid_percent':100*sum(correct_paths)/len(correct_paths),
 'incorrect_all_valid_percent':100*sum(incorrect_paths)/len(incorrect_paths)}
metrics={'accuracy_ci_95':accuracy_ci,'sc_curve_ci_95':sc_ci,'paired_counts':{f'{a}_vs_{b}':paired(pred[a],pred[b]) for a,b in pairs},
 'paired_difference_ci_95':{f'{a}_vs_{b}':ci(v) for (a,b),v in diffs.items()},'filter_then_vote':{k:v['real_vs_first_tied'] for k,v in selection.items() if isinstance(v,dict) and 'real_vs_first_tied' in v},
 'ten_x_greedy_budget':budget,'best_feasible_sc':max(feasible,key=lambda x:(x['Accuracy (%)'],x['N'])),'shared_wrong_answer_cases':shared,
 'summary':summary,'ablation':ablation,'bonus':bonus,'physical_runtime_seconds':sum(r['greedy']['time_seconds']+r['stage_metrics']['sample5_seconds']+r['stage_metrics']['extra10_seconds']+r['stage_metrics']['judge_seconds']+r['stage_metrics']['bonus_probability_seconds'] for r in records),
 'greedy_compliance_full_run':sum(r['greedy']['answer'] is not None for r in records),'sampled_compliance':sum(c['answer'] is not None for c in sampled),'sampled_total':len(sampled),
 'selection_analysis':selection,'product_length_bias':product,'audit':aud,'failure_cases':failures,'format_compliance':fmt,'compute_efficiency':compute,'bonus_analysis':ban,
 'sc_curve':curve,'bootstrap':{'resamples':1000,'seed':5326,'method':'paired percentile over problems'},
 'prompt_health':prompt_health,'judge_token_summary':judge_token_summary,'path_separation':path_separation,
 'run_provenance':run_provenance,
 'reproducibility':{'environment':records[0]['provenance']['environment'],'dataset_content_sha256':records[0]['provenance']['dataset_content_sha256'],
  'seed_base':records[0]['seed'],'seed_last':records[-1]['seed'],'problems':len(records)}}
if not PLOTS_ONLY:
 (OUT/'report_metrics.json').write_text(json.dumps(metrics,indent=2,ensure_ascii=False)+'\n',encoding='utf8')

def plots():
 import matplotlib.pyplot as plt
 from matplotlib.ticker import FuncFormatter
 figs=ROOT/'figures'; figs.mkdir(exist_ok=True)
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.2,'axes.labelsize':9,'axes.titlesize':9.5,
                      'xtick.labelsize':7.5,'ytick.labelsize':7.5,'legend.fontsize':7.2})
 blue='#0072B2'; orange='#E69F00'; green='#009E73'; red='#D55E00'; purple='#CC79A7'; gray='#6B7280'
 ns=[x['N'] for x in curve]; acc=[x['Accuracy (%)'] for x in curve]
 lower=[sc_ci[str(n)][0] for n in ns]; upper=[sc_ci[str(n)][1] for n in ns]
 styles=[('PRM min',3,'s',orange,'prm_min'),('PRM product',4,'D',green,'prm_product'),
         ('PRM penalty',5,'^',red,'prm_step_penalty_2')]

 # Figure 1: the two required scaling views.
 fig,axes=plt.subplots(2,1,figsize=(7.15,4.65))
 for panel,ax in enumerate(axes):
  xs=[50*n for n in ns] if panel==0 else [x['Avg Gen Tokens / Problem'] for x in curve]
  ax.fill_between(xs,lower,upper,color=blue,alpha=.14,linewidth=0)
  ax.plot(xs,acc,color=blue,marker='o',ms=2.8,lw=1.25)
  gx=50 if panel==0 else summary[0]['Avg Gen Tokens / Problem']
  ax.scatter(gx,summary[0]['Accuracy (%)'],marker='*',s=65,color=purple,zorder=4)
  ax.annotate('Greedy', (gx,summary[0]['Accuracy (%)']),xytext=(4,4),textcoords='offset points',fontsize=7)
  for label,i,mark,color,key in styles:
   row=summary[i]; bounds=accuracy_ci[key]
   x=row['Total LLM Calls'] if panel==0 else row['Avg Gen Tokens / Problem']+row['Avg Judge Tokens / Problem']
   ax.errorbar(x,row['Accuracy (%)'],yerr=[[row['Accuracy (%)']-bounds[0]],[bounds[1]-row['Accuracy (%)']]],
               fmt=mark,color=color,ms=5.5,capsize=2.5,lw=1,zorder=5)
   offsets={'PRM min':(-38,-16),'PRM product':(12,12),'PRM penalty':(12,-14)}
   ax.annotate(label.replace('PRM ',''),(x,row['Accuracy (%)']),xytext=offsets[label],
               textcoords='offset points',fontsize=6.8,color=color,
               arrowprops={'arrowstyle':'-','lw':.55,'color':color})
  sc_offsets={5:(0,-13),11:(-14,7),15:(12,7)}
  for n in (5,11,15):
   j=n-1; ax.annotate(f'SC-{n}',(xs[j],acc[j]),xytext=sc_offsets[n],textcoords='offset points',ha='center',fontsize=7,color=blue)
  ax.set_ylim(38,91); ax.grid(alpha=.22,lw=.5); ax.set_ylabel('Accuracy (%)')
  ax.set_title('(a) Calls' if panel==0 else '(b) Output-token budget',loc='left')
 axes[0].set_xlabel('Total LLM calls')
 axes[1].set_xlabel('Generated + judge output tokens per problem')
 axes[1].xaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:,.0f}'))
 axes[1].axvline(budget/50,color=gray,ls='--',lw=1)
 axes[1].annotate('10x greedy budget',(budget/50,40),xytext=(3,0),textcoords='offset points',rotation=90,va='bottom',fontsize=7,color=gray)
 fig.tight_layout(h_pad=1.0); fig.savefig(figs/'scaling_panels.pdf',bbox_inches='tight'); plt.close(fig)

 # Figure 2: paired differences. Counts are PRM-only correct / baseline-only correct.
 comparisons=[]
 for p,label in (('prm_min','Min'),('prm_product','Product'),('prm_step_penalty_2','Penalty')):
  for b,blabel in (('sc5','SC-5'),('sc15','SC-15')):
   key=f'{p}_vs_{b}'; c=metrics['paired_counts'][key]; interval=metrics['paired_difference_ci_95'][key]
   point=summary[keys.index(p)]['Accuracy (%)']-summary[keys.index(b)]['Accuracy (%)']
   comparisons.append((f'{label} - {blabel}',point,interval,c['prm_win'],c['baseline_win']))
 fig,ax=plt.subplots(figsize=(6.8,3.0)); ys=list(range(len(comparisons)))[::-1]
 for y,(label,point,interval,w,l) in zip(ys,comparisons):
  color=green if 'Product' in label else orange if 'Min' in label else red
  ax.errorbar(point,y,xerr=[[point-interval[0]],[interval[1]-point]],fmt='o',color=color,capsize=3,ms=4.5)
  ax.text(18.2,y,f'{w}/{l}',va='center',ha='right',fontsize=7.2)
 ax.axvline(0,color='black',lw=.8); ax.set_yticks(ys,[x[0] for x in comparisons]); ax.set_xlim(-18,20)
 ax.set_xlabel('Paired accuracy difference (percentage points)'); ax.grid(axis='x',alpha=.22,lw=.5)
 ax.text(18.2,len(comparisons)-.15,'wins/losses',ha='right',va='bottom',fontsize=7.2,color=gray)
 fig.tight_layout(); fig.savefig(figs/'paired_forest.pdf',bbox_inches='tight'); plt.close(fig)

 # Figure 3: accuracy and tie rate for the aggregation sweep.
 names=['Min','Product',r'Penalty $\lambda=0$',r'Penalty $\lambda=.5$',r'Penalty $\lambda=2$']
 vals=[x['Accuracy (%)'] for x in ablation]; ties=[x['Tie Rate (%)'] for x in ablation]
 colors=[orange,green,red,red,red]; x=list(range(len(names)))
 fig,axes=plt.subplots(1,2,figsize=(7.0,2.35),sharex=True)
 axes[0].bar(x,vals,color=colors,width=.68); axes[1].bar(x,ties,color=colors,width=.68)
 for ax,data,title in ((axes[0],vals,'Accuracy'),(axes[1],ties,'Tie rate')):
  ax.set_title(title,loc='left'); ax.set_xticks(x,names,rotation=18,ha='right'); ax.grid(axis='y',alpha=.2,lw=.5)
  ax.set_ylim(0,100); ax.set_ylabel('Percent')
  for i,v in enumerate(data): ax.text(i,v+2,f'{v:.0f}',ha='center',fontsize=7)
 fig.tight_layout(w_pad=1.1); fig.savefig(figs/'aggregation_ablation_plot.pdf',bbox_inches='tight'); plt.close(fig)

 # Figure 4: prefix growth and token asymmetry. Inputs are measured but excluded from the assignment budget.
 pos=sorted((int(k),v) for k,v in compute['mean_input_tokens_by_step_position'].items())
 fig,axes=plt.subplots(1,2,figsize=(7.1,2.45))
 axes[0].plot([x for x,_ in pos],[y for _,y in pos],color=blue,marker='o',ms=3,lw=1.2)
 axes[0].set(xlabel='One-based step position',ylabel='Mean judge input tokens',title='(a) Prefixes are resent')
 axes[0].grid(alpha=.22,lw=.5)
 method_names=['Greedy','SC-5','SC-15','Min','Product','Penalty']; gen=[r['Avg Gen Tokens / Problem'] for r in summary]
 jout=[r['Avg Judge Tokens / Problem'] for r in summary]
 jin=[0,0,0]+[compute['mean_judge_input_tokens_per_problem']]*3
 xx=list(range(6)); axes[1].bar(xx,gen,label='Generator output',color=blue)
 axes[1].bar(xx,jout,bottom=gen,label='Judge output',color=orange)
 axes[1].bar(xx,jin,bottom=[a+b for a,b in zip(gen,jout)],label='Judge input',color=gray)
 axes[1].set_xticks(xx,method_names,rotation=18,ha='right'); axes[1].set_ylabel('Tokens per problem')
 axes[1].set_title('(b) Token asymmetry'); axes[1].grid(axis='y',alpha=.22,lw=.5); axes[1].legend(frameon=False,fontsize=6.8)
 fig.tight_layout(w_pad=1.2); fig.savefig(figs/'compute_costs.pdf',bbox_inches='tight'); plt.close(fig)
try: plots()
except ModuleNotFoundError as e:
 if e.name!='matplotlib': raise
 subprocess.run(['py',str(Path(__file__)),'--plots-only','--plots-child'],check=True)
print(json.dumps({'records':len(records),'metrics':str(OUT/'report_metrics.json')},indent=2))
