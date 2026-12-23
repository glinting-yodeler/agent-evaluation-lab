"""Compute final-run formatting health from frozen completions without inference."""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

records=[json.loads(x) for x in Path('outputs/per_problem.jsonl').read_text(encoding='utf8').splitlines() if x.strip()]
candidates=[(r,c) for r in records for c in r['candidates']]
answers=Counter(c['answer'] for _,c in candidates if c['answer'] is not None)
answer_problems=defaultdict(set)
for r,c in candidates:
 if c['answer'] is not None: answer_problems[c['answer']].add(r['id'])
steps=[s for _,c in candidates for s in c['steps']]
planning=re.compile(r'^(?:Reasoning\s*)?(?:calculate|determine|find|compute|add|subtract)\b[^=\d]*[.!]?$',re.I)
result={
 'sampled_candidates':len(candidates),
 'parseable_candidates':sum(c['answer'] is not None for _,c in candidates),
 'parseable_percent':100*sum(c['answer'] is not None for _,c in candidates)/len(candidates),
 'token_limit_hits':sum(c['num_tokens']>=512 for _,c in candidates),
 'literal_reasoning_step_prefixes':sum(s.lstrip().startswith('Reasoning') for s in steps),
 'planning_only_step_heuristic_count':sum(bool(planning.fullmatch(s.strip())) for s in steps),
 'literal_example_trace_copies':sum('Two groups of three objects' in c['completion'] for _,c in candidates),
 'example_answer_copies_on_other_truths':sum(c['answer']==5 and r['ground_truth_answer']!=5 for r,c in candidates),
 'answer_frequency':{str(k):v for k,v in answers.most_common()},
 'answers_on_at_least_three_problems':{str(k):sorted(v) for k,v in answer_problems.items() if len(v)>=3},
}
Path('outputs/prompt_health_final.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
print(json.dumps(result,indent=2))
