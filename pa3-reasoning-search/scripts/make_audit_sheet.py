"""Create a deterministic, human-empty audit sheet from authentic judged steps."""
import csv
import json
import random
from pathlib import Path

records = [json.loads(line) for line in Path("outputs/per_problem.jsonl").read_text(encoding="utf-8").splitlines()]
invalid, valid = [], []
for record in records:
    for candidate_index, candidate in enumerate(record["candidates"][:5]):
        for step_index, (step, score, rationale) in enumerate(zip(
                candidate["steps"], candidate["step_scores"], candidate["rationales"])):
            row = {"problem_id": record["id"], "candidate_idx": candidate_index,
                   "step_idx": step_index + 1, "question": record["question"],
                   "preceding_steps": " || ".join(candidate["steps"][:step_index]) or "(no preceding steps)",
                   "current_step": step, "judge_verdict": "INVALID" if score == -1.0 else "VALID",
                   "judge_rationale": rationale, "human_label": "", "notes": ""}
            if "blue_bolts_white_bolts" in step or "Ã" in step or "�" in step:
                row["notes"] = "PRE-FLAG: garbled variable/encoding; inspect local semantics carefully."
            (invalid if score == -1.0 else valid).append(row)
rng = random.Random(5326)
picked_invalid = rng.sample(invalid, min(15, len(invalid)))
picked_valid = rng.sample(valid, 15)
rows = picked_invalid + picked_valid
assert len(rows) >= 30 and sum(r["judge_verdict"] == "INVALID" for r in rows) >= 10
path = Path("outputs/judge_audit_sheet.csv")
with path.open("w", encoding="utf-8-sig", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader(); writer.writerows(rows)
Path("outputs/judge_audit_README.md").write_text(
    "# Judge audit sampling protocol\n\n"
    "From the first five shared candidates of the final 50-problem run, all judged steps were split "
    "by judge verdict. Using `random.Random(5326)`, 15 judge-INVALID and 15 judge-VALID steps were "
    "sampled without replacement. `human_label` is deliberately empty and must be completed by the "
    "student under local-validity semantics. INVALID is the positive class.\n", encoding="utf-8")
print(path, len(rows))
