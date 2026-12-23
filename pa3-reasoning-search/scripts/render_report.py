"""Render the five-section report from frozen outputs/report_metrics.json."""
import json
from pathlib import Path
m=json.loads(Path('outputs/report_metrics.json').read_text(encoding='utf8'))
if not m.get('audit',{}).get('complete'): raise SystemExit('complete judge_audit_sheet.csv first')
records=[json.loads(x) for x in Path('outputs/per_problem.jsonl').read_text(encoding='utf8').splitlines() if x.strip()]
s=m['summary']; sel=m['selection_analysis']; au=m['audit']; ce=m['compute_efficiency']; fm=m['format_compliance']; ba=m['bonus_analysis']; fc=m['failure_cases']; rep=m['reproducibility']; env=rep['environment']; prov=m['run_provenance']; ps=m['path_separation']; la=sel['lambda_run_analysis']; fp=fc['false_positive']; fn=fc['false_negative']; shared=fc['shared_case']
def esc(x): return str(x).replace('\\',r'\textbackslash{}').replace('&',r'\&').replace('%',r'\%').replace('$',r'\$').replace('#',r'\#').replace('_',r'\_').replace('{',r'\{').replace('}',r'\}').replace('^',r'\^{}').replace('~',r'\~{}').replace('\n',r' \\ ')
labels=['greedy','sc5','sc15','prm_min','prm_product','prm_step_penalty_2']; names=['Greedy ($N=1$)','SC ($N=5$)','SC ($N=15$)','PRM min','PRM product','PRM penalty ($\lambda=2$)']
result_rows=[]
for name,row,key in zip(names,s,labels):
 acc=f"{row['Accuracy (%)']:.0f}"; acc=(r'\textbf{'+acc+'}') if row['Accuracy (%)']==max(x['Accuracy (%)'] for x in s) else acc
 result_rows.append(f"{name}&{acc}&[{m['accuracy_ci_95'][key][0]:.0f},{m['accuracy_ci_95'][key][1]:.0f}]&{row['Generation Calls']}&{row['Judge Calls']}&{row['Total LLM Calls']}&{row['Avg Gen Tokens / Problem']:.1f}&{row['Avg Judge Tokens / Problem']:.1f}&{row['Total Time (s)']:.1f}\\\\")
strategy_names={'min':'Min','product':'Product','step_penalty':'Step penalty'}
def lambda_text(x):
 value=x['Lambda']
 return '--' if value is None else f'{value:.1f}'
ablation='\n'.join(f"{strategy_names[x['Strategy']]}&{lambda_text(x)}&{x['Accuracy (%)']:.0f}&{x['Tie Rate (%)']:.0f}\\\\" for x in m['ablation'])
paired=[]
for p,pname in (('prm_min','Min'),('prm_product','Product'),('prm_step_penalty_2','Penalty')):
 for b,bname in (('sc5','SC-5'),('sc15','SC-15')):
  key=f'{p}_vs_{b}'; c=m['paired_counts'][key]; ci=m['paired_difference_ci_95'][key]
  paired.append(f"{pname} vs {bname}&{c['prm_win']}&{c['baseline_win']}&[{ci[0]:.0f},{ci[1]:.0f}]\\\\")
r05=next(r for r in records if r['id']=='gsm8k_test_05'); shared_candidate=r05['candidates'][1]; shared_step=shared_candidate['steps'][-1]; shared_rationale=shared_candidate['rationales'][-1]
result_table=''.join(result_rows); paired_table=''.join(paired)
tex=rf'''\documentclass[10pt,a4paper]{{article}}
\usepackage[margin=.72in]{{geometry}}\usepackage{{booktabs,graphicx,array,url,fancyhdr,float,caption}}\usepackage[T1]{{fontenc}}
\pagestyle{{fancy}}\fancyhf{{}}\lhead{{\small CS 5326 PA3}}\rhead{{\small 27100119}}\cfoot{{\thepage}}\renewcommand{{\headrulewidth}}{{.35pt}}\setlength{{\headheight}}{{13pt}}
\setlength{{\parindent}}{{0pt}}\setlength{{\parskip}}{{3pt}}\setlength{{\tabcolsep}}{{4pt}}\renewcommand{{\arraystretch}}{{1.05}}
\captionsetup{{font=small,skip=3pt}}
\newcommand{{\tracebox}}[1]{{\begin{{center}}\fbox{{\parbox{{.94\linewidth}}{{\small\ttfamily #1}}}}\end{{center}}}}
\begin{{document}}
\thispagestyle{{plain}}
\noindent\textbf{{Search over reasoning with a step-level PRM stand-in}}\hfill CS 5326\hfill Roll 27100119
\vspace{{2pt}}\hrule\vspace{{5pt}}
\section{{Benchmark Results and Scaling Curves}}
\begin{{table}}[H]\centering\caption{{Results on the 50-problem benchmark. Token columns are per problem.}}\scriptsize\resizebox{{\linewidth}}{{!}}{{\begin{{tabular}}{{lrrrrrrrr}}\toprule
Method&Acc. (\%)&95\% CI&Gen.&Judge&Total&Gen. tok./prob.&Judge tok./prob.&Time (s)\\\midrule
{result_table}\bottomrule\end{{tabular}}}}\end{{table}}
Table 1 covers one frozen run. Accuracy intervals use 1,000 percentile bootstrap resamples over problems with seed 5326. Calls count generated sequences and individually judged steps. The three PRM rows reuse the same five candidates and 1,220 judge decisions.

SC-1 from the sampled pool reached {m['sc_curve'][0]['Accuracy (%)']:.0f}\%, below the separate greedy decode at {s[0]['Accuracy (%)']:.0f}\%. SC-5 reached {s[1]['Accuracy (%)']:.0f}\%, and SC-15 reached {s[2]['Accuracy (%)']:.0f}\%. Product was the most accurate PRM variant at {s[4]['Accuracy (%)']:.0f}\%, two points below SC-15. Greedy parsed 50/50 answers; the sampled pool parsed {fm['sampled_total']-fm['sampled_parse_failures']}/{fm['sampled_total']}. Pass@5 was {fm['oracle5_percent']:.0f}\%, and pass@15 was {fm['oracle15_percent']:.0f}\%.
\begin{{figure}}[H]\centering\includegraphics[width=.98\linewidth]{{figures/scaling_panels.pdf}}
\caption{{PRM accuracies are comparable to larger-$N$ self-consistency, but PRM requires substantially more calls. Generator and judge calls have different output lengths, so panel (b) gives a different cost comparison. Shading and error bars show 95\% bootstrap intervals. The dashed line in (b) marks the exact $10\times$ greedy output-token budget.}}\end{{figure}}
\newpage
\begin{{figure}}[t]\centering\includegraphics[width=.96\linewidth]{{figures/paired_forest.pdf}}
\caption{{Paired PRM-minus-SC accuracy differences. A win is a problem where only PRM is correct; a loss is one where only the named SC baseline is correct. Every interval crosses zero.}}\end{{figure}}
\begin{{table}}[H]\centering\caption{{Paired PRM comparisons. Wins count problems correct only under PRM; losses count problems correct only under the baseline.}}\small\begin{{tabular}}{{lrrr}}\toprule Comparison&PRM wins&Baseline wins&95\% paired CI (points)\\\midrule
{paired_table}\bottomrule\end{{tabular}}\end{{table}}
Table 2 uses the same 1,000 bootstrap index sets as the method intervals. Product beat SC-5 alone on four problems and lost on one, but its interval was $[-2,16]$ points. Against SC-15 it won on three and lost on four, with interval $[-12,8]$. The other four comparisons also include zero. None of the six observed differences exceeds the sampling uncertainty. This result does not establish that the methods are equal.

The SC curve was not monotone: SC-11 and SC-12 were 74\%, SC-13 and SC-14 were 78\%, and SC-15 returned to 76\%. Majority vote can change when an additional path joins the pool, so a larger $N$ need not improve every finite sample. The wide problem-bootstrap bands, rather than the two-point difference between product and SC-15, set the scale of the uncertainty.

Eight sampled paths reached the 512-token cap, and seven lacked a final answer. Both methods face the same formatting failures in the shared candidate pool, so differences cannot be attributed to separately sampled candidate sets. Min raised accuracy from 68\% to 72\%, recovering 28.6\% of the 14-point gap between SC-5 and pass@5.
\newpage
\section{{Path Score Aggregation Ablation}}
\begin{{table}}[H]\centering\caption{{Aggregation ablation on the shared first-five candidate pools.}}\small\begin{{tabular}}{{lrrr}}\toprule Strategy&$\lambda$&Accuracy (\%)&Tie rate (\%)\\\midrule
{ablation}\bottomrule\end{{tabular}}\end{{table}}
Let $T$ be the number of judged steps and $E$ the number marked INVALID. Min is $+1$ only when $E=0$, so it is a binary filter. Among surviving $+1$ paths, majority vote chooses the answer and original index breaks any remaining tie. Min tied on 80\% of problems; the mean tied-set size was 3.26, and all five paths survived on 8/50 problems. This weak filter explains the four-point gain over SC-5 and the low recovery of the pass@5 gap.

For binary decisions, product is $0.99^{{T-E}}0.01^E$. For the sequence $[+1,+1,-1,+1]$, min is $-1$ and product is $0.99^3(0.01)=0.0097$. Step penalty has mean $0.5$, so its score is $0.0$ at $\lambda=0.5$ and $-1.5$ at $\lambda=2.0$. Each additional INVALID verdict strongly penalizes product for the path lengths observed here; among all-valid paths, product favors shorter reasoning. Product selected 4.36 steps on average, compared with 4.72 for min and 4.88 over all candidates. It reduced ties to 42\%, but its 74\% accuracy did not exceed SC-15.

Step penalty is $S=1-2E/T-\lambda E$; an empty path scores $-1$. Equal-$E$ candidates keep the same relative order as $\lambda$ changes. There was an eligible all-valid path on 42/50 problems, and such paths score 1 for both coefficients. Each of the remaining eight pools also kept the same unique winner. Thus $\lambda=0.5$ and $2.0$ selected the same candidate, answer, and tied set on 50/50 problems. Sorting eligible candidates by descending score and then original index gave the same complete order on {la['same_full_order_count']}/50 pools. Complete ordering changed in two pools without changing the winner: gsm8k\_test\_29 has an endpoint tie at $\lambda=0.5$, while gsm8k\_test\_30 has losing-candidate crossings near $\lambda=0.571$ and $0.889$.

The bonus used first-token logits for token IDs {ba['valid_token_ids'][0]} (VALID) and {ba['invalid_token_ids'][0]} (INVALID), followed by a two-token softmax. It reached 74\% with no ties. {ba['extreme_probability_count']}/{ba['step_probabilities']} probabilities were above $.99$ or below $.01$, and none disagreed with the binary verdict. The extra confidence values removed ties but did not change accuracy.
\newpage
\section{{Failure Mode and Judge Error Analysis}}
\textbf{{Judge False Positive: flawed step marked VALID.}} On gsm8k\_test\_32, candidate 4 first gave the three guesses as 80, 100, and 100. Step 4 was:
\tracebox{{{esc(fp['current_step'])}}}
The judge wrote, ``{esc(fp['judge_rationale'])}'' Manual review labels the step INVALID: $(80+100+100)/3=93.33\ldots$, not 100. This case was selected from the frozen pool and is outside the 30-step audit.

\textbf{{Judge False Negative: valid step marked INVALID.}} On gsm8k\_test\_34, the path derived $S=40$ from $G=S+30$ and $G+S=110$. The preceding step then set $G=40+30$; the current step was:
\tracebox{{{esc(fn['current_step'])}}}
The judge wrote, ``{esc(fn['judge_rationale'])}'' The audit label is VALID. A step need not repeat the addition after the preceding line has set it up. This error is a demand for extra working, not a mathematical objection.

\textbf{{Mode Collapse / Shared Flawed Premise.}} On gsm8k\_test\_05, the truth was 20 and the first-five answers were {esc(shared['answers'])}. Three paths returned 40. One ended with:
\tracebox{{{esc(shared_step)}}}
The judge marked this step INVALID: ``{esc(shared_rationale)}'' The shared error was to treat the 40 cups already fed as the amount for the final meal, instead of using three cups per chicken for the day and subtracting those 40 cups. SC-5 and min selected 40; product and penalty selected candidate 0's answer 2. The five binary score sequences were {esc(shared['scores'])}. No method selected 20.

The audit used a deterministic stratified sample: 15 judge-INVALID and 15 judge-VALID steps, sampled without replacement with seed 5326. Labels apply local validity, so preceding steps are assumed correct.
\begin{{table}}[H]\centering\caption{{Human audit confusion matrix with INVALID as the positive class.}}\small\begin{{tabular}}{{lrr}}\toprule &Human INVALID&Human VALID\\\midrule
Judge INVALID&TP = {au['tp']}&FP = {au['fp']}\\ Judge VALID&FN = {au['fn']}&TN = {au['tn']}\\\bottomrule\end{{tabular}}\\[3pt]
Precision {au['precision_percent']:.1f}\%; recall {au['recall_percent']:.1f}\%; specificity {au['specificity_percent']:.1f}\%.\end{{table}}
Under the manual's case names, a flawed step marked VALID is a false positive; with INVALID treated as positive in Table 4, it occupies the FN cell. A valid step marked INVALID is called a false negative in the case taxonomy but occupies the FP cell in Table 4.

Of 1,220 judged steps, 955 (78.3\%) were marked VALID, and 15 of those were audited. Zero errors in 15 observations leaves a one-sided 95\% Clopper--Pearson upper bound of $1-0.05^{{1/15}}=18.1\%$ on the false-accept rate. The zero FN cell therefore does not show that the judge never accepts a flawed step. The gsm8k\_test\_32 example lies outside the audit: the judge accepted an average of 100 although the correct value is 93.33. The audit contains six false rejections on the INVALID side, where the judge demanded shown work or rechecked an earlier premise. Stratified sampling prevents using Table 4 to estimate prevalence; across the full pool, 265/1,220 steps (21.7\%) were marked INVALID.

The 7B judge catches setup and arithmetic errors that it recomputes. In gsm8k\_test\_05 it rejected the final-meal calculation based on the wrong feed premise. It still missed gsm8k\_test\_32 because it did not recompute the stated average.

The opposite error appears six times in the audit, giving 60.0\% precision for INVALID detection. These false rejections include valid restatements, planning lines, conclusions, and arithmetic already established in the prefix. The judge therefore demands extra working and sometimes rechecks earlier premises despite the local-validity instruction.

A 1.5B self-verifier would share more of the generator's blind spots and have less capacity to recompute arithmetic. On gsm8k\_test\_05, three of five paths shared the same wrong premise and the answers were $[2,40,0,40,40]$. This self-agreement would likely increase false accepts.

At candidate level, {ps['correct_all_valid_count']}/{ps['correct_paths']} correct first-five paths ({ps['correct_all_valid_percent']:.1f}\%) had min score $+1$, compared with {ps['incorrect_all_valid_count']}/{ps['incorrect_paths']} incorrect paths ({ps['incorrect_all_valid_percent']:.1f}\%). Min separates many correct and incorrect paths. It still leaves several candidates tied, and a globally wrong path can contain only locally valid judged steps.
\section{{Test-Time Compute Efficiency}}
\begin{{figure}}[H]\centering\includegraphics[width=.82\linewidth]{{figures/compute_costs.pdf}}
\caption{{Judge prompts grow with step position because each prefix is resent. The stacked bars show measured output tokens and judge input tokens separately. Generator input tokens are not shown. The assignment's budget counts only generator and judge output tokens.}}\end{{figure}}
The exact budget is $10\times9{{,}}633=96{{,}}330$ output tokens. Generator output averaged {ce['generator_output_tokens_per_call']:.1f} tokens per call, compared with {ce['judge_output_tokens_per_call']:.1f} for the judge. Judge inputs totaled {ce['total_judge_input_tokens']:,} tokens ({ce['mean_judge_input_tokens_per_step']:.1f} per step), increasing from {ce['mean_input_tokens_by_step_position']['1']:.0f} at step 1 to {ce['mean_input_tokens_by_step_position']['19']:.0f} at step 19. Judging took {ce['judge_time_share_percent_of_prm_inference']:.1f}\% of PRM sampling-plus-judging time.

Under this budget, self-consistency is the better allocation in this run. At the same 74\% accuracy, PRM product used 96,776 output tokens versus 91,648 for SC-11: 5,128 more tokens, or 5.6\%. That comparison excludes 371,721 judge input tokens. PRM product also took {ce['prm_wall_time_vs_sc5_ratio']:.2f}$\times$ SC-5 wall time, so the extra compute bought no accuracy over SC-11. PRM used {ce['prm_output_vs_greedy_ratio']:.2f}$\times$ greedy output tokens and {ce['prm_calls_vs_sc5_ratio']:.2f}$\times$ the calls of SC-5. This is a budget comparison; the paired intervals do not show statistical superiority for SC.

\section{{Reproducibility and Limitations}}
\begin{{table}}[H]\centering\caption{{Recorded environment and inference settings.}}\scriptsize\begin{{tabular}}{{p{{3.1cm}}p{{10.2cm}}}}\toprule
Item&Recorded setting\\\midrule
Hardware&Kaggle, two Tesla T4 GPUs\\
Runtime&{m['physical_runtime_seconds']:.1f} s for timed inference stages; model loading excluded\\
Seeds&$5326+i$ for problem indices 0--49 (5326--5375)\\
Libraries&Python {esc(env.get('python','not recorded'))}; PyTorch {esc(env['torch'])}; Transformers {esc(env['transformers'])}; bitsandbytes {esc(env['bitsandbytes'])}; NumPy not recorded\\
CUDA&PyTorch build cu130; runtime and driver versions not recorded\\
Generator&Qwen2.5-1.5B-Instruct, fp16; temperature {prov['sampling']['temperature']}, top-p {prov['sampling']['top_p']}, top-k {prov['sampling']['top_k']}, repetition penalty {prov['sampling']['repetition_penalty']}, max {prov['sampling']['max_new_tokens']} tokens\\
Judge&Qwen2.5-7B-Instruct, NF4; max {prov['judge_max_new_tokens']} output tokens\\\bottomrule
\end{{tabular}}\end{{table}}

Run from scratch with \texttt{{python run\_all.py fresh}} followed by \texttt{{python run\_all.py run}}; the latter performs any missing compliance check. Rebuild the report with \texttt{{python scripts/build\_report.py}}. Raw-file SHA-256 begins \texttt{{{prov['files']['data/gsm8k_test_50.jsonl'][:12]}}}; canonical parsed-content SHA-256 begins \texttt{{{rep['dataset_content_sha256'][:12]}}}. Full values are in \path{{outputs/run_provenance.json}}. The hashes cover different representations. The parser and CLI were edited after the GPU run and reproduced all stored answers across 800 completions; no result was rerun.

A prompted judge is not a calibrated value function or a PRM trained on step labels. PRM800K supplies human process labels, while Math-Shepherd derives supervision from rollouts; this experiment uses neither signal. Binary decisions create large tied sets. Local validity tests one deduction under an assumed prefix, so it can accept a globally wrong path and does not inspect the final-answer line. The Qwen models can also share family-specific blind spots. NF4 effects were not isolated. The sample has 50 problems and one seed protocol, so its confidence intervals remain wide.

\textbf{{References.}} Cobbe et al. (2021), \emph{{Training Verifiers to Solve Math Word Problems}}; Lightman et al. (2023), \emph{{Let's Verify Step by Step}} (PRM800K); Wang et al. (2024), \emph{{Math-Shepherd}}; Wang et al. (2023), \emph{{Self-Consistency Improves Chain of Thought Reasoning}}; Qwen Team (2024), \emph{{Qwen2.5 Technical Report}}.
\end{{document}}'''
Path('REPORT.tex').write_text(tex,encoding='utf8'); print('REPORT.tex generated from frozen outputs')
