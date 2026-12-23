"""Cross-check the compiled report against artifact-derived report metrics."""
import json, re
from pathlib import Path
from pypdf import PdfReader
m=json.loads(Path('outputs/report_metrics.json').read_text(encoding='utf8'))
pdf=PdfReader('REPORT.pdf'); text=' '.join((p.extract_text() or '') for p in pdf.pages); norm=' '.join(text.split())
assert 5 <= len(pdf.pages) <= 6, f'expected 5-6 pages, got {len(pdf.pages)}'
for heading in ('Benchmark Results and Scaling Curves','Path Score Aggregation Ablation','Failure Mode and Judge Error Analysis','Test-Time Compute','Reproducibility and Limitations'):
 assert heading in norm, f'missing section: {heading}'
assert 'TODO' not in norm and 'placeholder text' not in norm
for name,row in zip(('Greedy','SC-5','SC-15','PRM min','PRM product','PRM penalty'),m['summary']):
 assert name in norm
 assert f"{row['Accuracy (%)']:.0f}%" in norm
required=[f"{m['selection_analysis']['min']['mean_tied_set_size']:.2f}",f"{m['product_length_bias']['mean_selected_steps_product']:.2f}",
 f"{m['product_length_bias']['mean_selected_steps_min']:.2f}",f"{m['audit']['specificity_percent']:.1f}%",
 f"{m['audit']['population_invalid']}/{m['audit']['population_steps']:,}",
 f"{m['format_compliance']['oracle5_percent']:.0f}%",f"{m['format_compliance']['oracle15_percent']:.0f}%",
 f"{m['compute_efficiency']['generator_output_tokens_per_call']:.1f}",f"{m['compute_efficiency']['judge_output_tokens_per_call']:.1f}",
 f"{m['compute_efficiency']['total_judge_input_tokens']:,}",f"{m['compute_efficiency']['prm_total_output_tokens']:,.0f}",
 str(m['bonus_analysis']['extreme_probability_count']),str(m['bonus_analysis']['valid_token_ids'][0]),str(m['bonus_analysis']['invalid_token_ids'][0]),
 f"{m['path_separation']['correct_all_valid_percent']:.1f}%",f"{m['path_separation']['incorrect_all_valid_percent']:.1f}%",
 '955','78.3%','18.1%','5,128','5.6%','0.0097']
for value in required: assert value in norm, f'missing artifact-derived report value: {value}'
for key,bounds in m['paired_difference_ci_95'].items():
 rendered=f"[{bounds[0]:.0f},{bounds[1]:.0f}]"; assert rendered in norm, f'missing paired CI {key}: {rendered}'
print(f'report numeric checks PASS; pages={len(pdf.pages)}; checked={len(required)} critical derived values')
