"""End-to-end PA3 benchmark runner, analysis, and artifact validator.

README: ``python run_all.py run`` runs or resumes complete-problem checkpoints.
``python run_all.py validate`` regenerates and validates all required JSONs offline.
``python run_all.py smoke`` executes one full-protocol problem without changing the benchmark.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.generation import compute_majority_vote, format_step_prompt, run_greedy, run_self_consistency
from src.prm_judge import score_path_with_probs
from src.search import (run_compute_matched_self_consistency, run_prm_best_of_n,
                        select_best_path, select_best_path_probs)
from src.utils import load_models, make_hf_generate_fn, make_hf_judge_fn, set_seed_for_problem

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "gsm8k_test_50.jsonl"
OUTPUTS = ROOT / "outputs"
RECORDS = OUTPUTS / "per_problem.jsonl"
PROVENANCE = OUTPUTS / "run_provenance.json"
JUDGE_INPUTS = OUTPUTS / "judge_token_instrumentation.json"
EXPECTED_CANONICAL_DATA_SHA256 = "76e5d15c98dd603f92ed0208c67a454e4d8974a629fc76f872b783856120fe23"
METHODS = [
    "Greedy (N=1)", "Self-Consistency (N=5)", "Compute-Matched SC (N=15)",
    "PRM Best-of-5 (min)", "PRM Best-of-5 (product)",
    "PRM Best-of-5 (step_penalty, lambda=2.0)",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inference_fingerprint() -> dict[str, Any]:
    files = [ROOT / "src" / name for name in ("generation.py", "extraction.py", "prm_judge.py", "search.py", "utils.py")]
    files += [ROOT / "run_all.py", DATA]
    payload = {
        "files": {str(path.relative_to(ROOT)).replace("\\", "/"): sha256(path) for path in files},
        "generator_model": "Qwen/Qwen2.5-1.5B-Instruct", "generator_precision": "float16",
        "judge_model": "Qwen/Qwen2.5-7B-Instruct", "judge_precision": "NF4",
        "seed_base": 5326, "sampling": {"temperature": 0.7, "top_p": 1.0, "top_k": 0,
        "repetition_penalty": 1.0, "max_new_tokens": 512}, "judge_max_new_tokens": 96,
    }
    payload["fingerprint_sha256"] = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    return payload


def verify_or_create_provenance(has_records: bool) -> None:
    current = inference_fingerprint()
    if has_records:
        if not PROVENANCE.exists():
            raise RuntimeError("existing checkpoints lack provenance; use `python run_all.py fresh`")
        stored = json.loads(PROVENANCE.read_text(encoding="utf-8"))
        compatible = {stored.get("fingerprint_sha256"), *stored.get("compatible_post_run_fingerprints", [])}
        if current["fingerprint_sha256"] not in compatible:
            raise RuntimeError("incompatible checkpoint fingerprint; use `python run_all.py fresh`")
    else:
        OUTPUTS.mkdir(exist_ok=True)
        current["created_at_utc"] = datetime.now(timezone.utc).isoformat()
        PROVENANCE.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")


def prepare_fresh_run() -> None:
    archive = ROOT / "previous_runs" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    names = ["per_problem.jsonl", "run_provenance.json", "judge_token_instrumentation.json",
             "results_summary.json", "aggregation_ablation.json", "sc_scaling_curve.json",
             "bonus_logprob.json", "greedy_compliance.jsonl", "greedy_compliance_summary.json"]
    existing = [OUTPUTS / name for name in names if (OUTPUTS / name).exists()]
    if existing:
        archive.mkdir(parents=True, exist_ok=False)
        for path in existing:
            shutil.move(str(path), str(archive / path.name))
        print(f"Preserved previous outputs in {archive}")
    verify_or_create_provenance(False)


def load_benchmark() -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 50 and len({row["id"] for row in rows}) == 50
    assert all(type(row["ground_truth_answer"]) is int for row in rows)
    canonical = json.dumps(rows, sort_keys=True).encode("utf-8")
    assert hashlib.sha256(canonical).hexdigest() == EXPECTED_CANONICAL_DATA_SHA256, "benchmark content mismatch"
    return rows


def atomic_write_records(records: list[dict[str, Any]]) -> None:
    OUTPUTS.mkdir(exist_ok=True)
    temporary = RECORDS.with_suffix(".jsonl.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(RECORDS)


def load_records() -> list[dict[str, Any]]:
    if not RECORDS.exists():
        return []
    return [json.loads(line) for line in RECORDS.read_text(encoding="utf-8").splitlines() if line.strip()]


def selected(candidate_pool: list[dict[str, Any]], strategy: str, penalty: float = 2.0) -> dict[str, Any]:
    winner = select_best_path(candidate_pool, strategy, penalty)
    winner_index = next(i for i, candidate in enumerate(candidate_pool)
                        if candidate is winner or all(candidate.get(k) == winner.get(k) for k in ("answer", "completion", "step_scores")))
    return {"answer": winner.get("answer"), "candidate_index": winner_index,
            "path_score": winner["path_score"], "num_tied": winner["num_tied"]}


def run_benchmark(smoke: bool = False) -> None:
    benchmark = load_benchmark()
    limit = 1 if smoke else 50
    if smoke:
        output_path = OUTPUTS / "smoke_record.json"
    existing = [] if smoke else load_records()
    if not smoke:
        verify_or_create_provenance(bool(existing))
    gen_model, gen_tokenizer, judge_model, judge_tokenizer = load_models()
    gen_model.eval(); judge_model.eval()
    if not smoke and not existing:
        compliance_path = OUTPUTS / "greedy_compliance_summary.json"
        expected_prompt_hash = hashlib.sha256(format_step_prompt("").encode()).hexdigest()
        compliance = (json.loads(compliance_path.read_text(encoding="utf-8"))
                      if compliance_path.exists() else {})
        if compliance.get("prompt_sha256") != expected_prompt_hash:
            print("Greedy compliance is missing or stale; running it automatically.", flush=True)
            run_greedy_compliance(gen_model, gen_tokenizer)
            compliance = json.loads(compliance_path.read_text(encoding="utf-8"))
        if compliance.get("parseable", 0) < 48:
            raise RuntimeError("project quality gate failed: fewer than 48/50 greedy answers were parseable")
    if existing:
        print(f"Resuming from {len(existing)} complete records")
    generate_fn = make_hf_generate_fn(gen_model, gen_tokenizer)
    judge_fn = make_hf_judge_fn(judge_model, judge_tokenizer)
    hardware = describe_environment()
    records = list(existing)
    for index, problem in enumerate(benchmark[:limit]):
        if index < len(records):
            assert records[index]["id"] == problem["id"]
            continue
        set_seed_for_problem(index)
        greedy = run_greedy(question=problem["question"], generate_fn=generate_fn)
        sampled5 = run_self_consistency(question=problem["question"], n=5, generate_fn=generate_fn)
        judge_elapsed = [0.0]; judge_io = []
        def timed_judge(prompt):
            started = time.perf_counter(); result = judge_fn(prompt)
            judge_elapsed[0] += time.perf_counter() - started
            judge_io.append({"input_tokens": int(result.get("input_tokens", 0)),
                             "output_tokens": int(result.get("num_tokens", 0))})
            return result
        prm_min = run_prm_best_of_n(
            question=problem["question"], candidates=sampled5["candidates"],
            aggregation_strategy="min", judge_fn=timed_judge)
        first5 = prm_min["candidates"]
        # Judge once physically, then reuse the augmented pool only for selection.
        selection_seconds = {}
        selections = {}
        for key, strategy, penalty in (("min", "min", 2.0), ("product", "product", 2.0),
                                       ("step_penalty_2", "step_penalty", 2.0)):
            selection_started = time.perf_counter()
            selections[key] = selected(first5, strategy, penalty)
            selection_seconds[key] = time.perf_counter() - selection_started
        bonus_started = time.perf_counter()
        bonus_calls = 0
        tokenization_method = None
        for candidate in first5:
            probability_result = score_path_with_probs(
                judge_model, judge_tokenizer, problem["question"], candidate)
            candidate["step_probs"] = probability_result["step_probs"]
            candidate["probability_tokenization_method"] = probability_result["tokenization_method"]
            candidate["valid_token_ids"] = probability_result["valid_token_ids"]
            candidate["invalid_token_ids"] = probability_result["invalid_token_ids"]
            tokenization_method = probability_result["tokenization_method"]
            bonus_calls += probability_result["probability_calls"]
        bonus_seconds = time.perf_counter() - bonus_started
        bonus_selected = select_best_path_probs(first5)
        bonus_index = next(i for i, c in enumerate(first5)
                           if c.get("completion") == bonus_selected.get("completion"))
        compute_matched = run_compute_matched_self_consistency(
            question=problem["question"], target_calls=15,
            existing_candidates=first5, generate_fn=generate_fn)
        candidates = compute_matched["candidates"]
        first5 = candidates[:5]
        record = {
            "id": problem["id"], "question": problem["question"],
            "ground_truth_answer": problem["ground_truth_answer"], "problem_index": index,
            "seed": 5326 + index, "greedy": greedy, "candidates": candidates,
            "predictions": {
                "greedy": greedy["answer"],
                "sc5": compute_majority_vote([c["answer"] for c in first5]),
                "sc15": compute_majority_vote([c["answer"] for c in candidates]),
                "prm_min": selections["min"],
                "prm_product": selections["product"],
                "prm_step_penalty_2": selections["step_penalty_2"],
                "prm_product_logprob": {"answer": bonus_selected.get("answer"),
                    "candidate_index": bonus_index, "path_score": bonus_selected["path_score"],
                    "num_tied": bonus_selected["num_tied"]},
            },
            "stage_metrics": {
                "sample5_seconds": sampled5["time_seconds"],
                "extra10_seconds": compute_matched["time_seconds"],
                "judge_seconds": judge_elapsed[0], "judge_calls": prm_min["judge_calls"],
                "judge_tokens": prm_min["judge_tokens"], "selection_seconds": selection_seconds,
                "bonus_probability_seconds": bonus_seconds, "bonus_probability_calls": bonus_calls,
                "bonus_tokenization_method": tokenization_method,
            },
            "provenance": {"dataset_content_sha256": EXPECTED_CANONICAL_DATA_SHA256, "environment": hardware},
        }
        if smoke:
            OUTPUTS.mkdir(exist_ok=True)
            output_path.write_text(json.dumps(record, indent=2, allow_nan=False), encoding="utf-8")
        else:
            records.append(record); atomic_write_records(records)
            instrumentation = json.loads(JUDGE_INPUTS.read_text(encoding="utf-8")) if JUDGE_INPUTS.exists() else []
            layout = [(ci, si, len(candidate["steps"])) for ci, candidate in enumerate(first5)
                      for si in range(len(candidate["steps"]))]
            assert len(layout) == len(judge_io)
            instrumentation.append({"id": problem["id"], "problem_index": index,
                "binary_verdict_calls": [{"candidate_index": ci, "step_index": si,
                    "path_steps": length, **io} for (ci, si, length), io in zip(layout, judge_io)],
                "bonus_probability_calls": bonus_calls})
            JUDGE_INPUTS.write_text(json.dumps(instrumentation, indent=2) + "\n", encoding="utf-8")
        print(f"[{index + 1}/{limit}] {problem['id']} greedy={greedy['answer']} sc5={record['predictions']['sc5']} sc15={record['predictions']['sc15']}", flush=True)
    if not smoke:
        analyze_and_validate()


def describe_environment() -> dict[str, Any]:
    import torch
    import transformers
    try:
        import bitsandbytes
        bnb = bitsandbytes.__version__
    except Exception as exc:
        bnb = f"unavailable: {type(exc).__name__}"
    return {"python": sys.version.split()[0], "platform": platform.platform(),
            "torch": torch.__version__, "transformers": transformers.__version__, "bitsandbytes": bnb,
            "cuda_device_count": torch.cuda.device_count(),
            "cuda_devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            "generator": "Qwen/Qwen2.5-1.5B-Instruct fp16",
            "judge": "Qwen/Qwen2.5-7B-Instruct NF4 4-bit"}


def run_greedy_compliance(model=None, tokenizer=None) -> None:
    """Run the project's all-50 greedy delimiter quality check."""
    from src.utils import make_hf_generate_fn

    benchmark = load_benchmark()
    if model is None or tokenizer is None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        model_id = "Qwen/Qwen2.5-1.5B-Instruct"
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.float16 if device != "cpu" else torch.float32,
            device_map={"": device} if device != "cpu" else None)
    model.eval()
    generate_fn = make_hf_generate_fn(model, tokenizer)
    rows = []
    for index, problem in enumerate(benchmark):
        set_seed_for_problem(index)
        result = run_greedy(question=problem["question"], generate_fn=generate_fn)
        rows.append({"id": problem["id"], "problem_index": index, "seed": 5326 + index,
                     "completion": result["completion"], "steps": result["steps"],
                     "answer": result["answer"], "generated_tokens": result["generated_tokens"],
                     "time_seconds": result["time_seconds"]})
        print(f"[{index + 1}/50] parseable={result['answer'] is not None}", flush=True)
    OUTPUTS.mkdir(exist_ok=True)
    (OUTPUTS / "greedy_compliance.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows), encoding="utf-8")
    parseable = sum(row["answer"] is not None for row in rows)
    summary = {"parseable": parseable, "total": 50,
               "compliance_percent": 2.0 * parseable,
               "example_answer_copies_on_other_truths": sum(
                   row["answer"] == 5 and benchmark[row["problem_index"]]["ground_truth_answer"] != 5 for row in rows),
               "literal_example_trace_copies": sum(
                   "Two groups of three objects" in row["completion"] for row in rows),
               "token_limit_hits": sum(row["generated_tokens"] >= 512 for row in rows),
               "prompt_sha256": hashlib.sha256(format_step_prompt("").encode()).hexdigest()}
    (OUTPUTS / "greedy_compliance_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


def accuracy(predictions: list[Any], truths: list[int]) -> float:
    return 100.0 * sum(pred == truth for pred, truth in zip(predictions, truths)) / len(truths)


def analyze_and_validate() -> None:
    benchmark, records = load_benchmark(), load_records()
    assert len(records) == 50
    truths = [row["ground_truth_answer"] for row in benchmark]
    keys = ["greedy", "sc5", "sc15", "prm_min", "prm_product", "prm_step_penalty_2"]
    prediction_lists = {key: [] for key in keys}
    total_judge_calls = total_judge_tokens = 0
    for index, (source, record) in enumerate(zip(benchmark, records)):
        assert record["id"] == source["id"] and record["question"] == source["question"]
        assert record["ground_truth_answer"] == source["ground_truth_answer"] and record["seed"] == 5326 + index
        assert len(record["candidates"]) == 15
        first5 = record["candidates"][:5]
        for candidate in first5:
            assert len(candidate["steps"]) == len(candidate["step_scores"]) == len(candidate["rationales"]) == len(candidate["raw_judge_outputs"])
        reconstructed = {
            "greedy": record["greedy"]["answer"],
            "sc5": compute_majority_vote([c["answer"] for c in first5]),
            "sc15": compute_majority_vote([c["answer"] for c in record["candidates"]]),
            "prm_min": selected(first5, "min")["answer"],
            "prm_product": selected(first5, "product")["answer"],
            "prm_step_penalty_2": selected(first5, "step_penalty", 2.0)["answer"],
        }
        for key in keys:
            stored = record["predictions"][key]
            stored_answer = stored.get("answer") if isinstance(stored, dict) else stored
            assert stored_answer == reconstructed[key]
            prediction_lists[key].append(reconstructed[key])
        total_judge_calls += sum(len(c["steps"]) for c in first5)
        total_judge_tokens += record["stage_metrics"]["judge_tokens"]
    gen_greedy = sum(r["greedy"]["generated_tokens"] for r in records)
    gen5 = sum(sum(c["num_tokens"] for c in r["candidates"][:5]) for r in records)
    gen15 = sum(sum(c["num_tokens"] for c in r["candidates"]) for r in records)
    greedy_time = sum(r["greedy"]["time_seconds"] for r in records)
    sample5_time = sum(r["stage_metrics"]["sample5_seconds"] for r in records)
    extra10_time = sum(r["stage_metrics"]["extra10_seconds"] for r in records)
    judge_time = sum(r["stage_metrics"]["judge_seconds"] for r in records)
    selection_totals = {key: sum(r["stage_metrics"].get("selection_seconds", {}).get(key, 0.0) for r in records)
                        for key in ("min", "product", "step_penalty_2")}
    costs = [(50, 0, gen_greedy, 0, greedy_time), (250, 0, gen5, 0, sample5_time),
             (750, 0, gen15, 0, sample5_time + extra10_time)] + [
             (250, total_judge_calls, gen5, total_judge_tokens,
              sample5_time + judge_time + selection_totals[key])
             for key in ("min", "product", "step_penalty_2")]
    summary = []
    for method, key, cost in zip(METHODS, keys, costs):
        gc, jc, gt, jt, seconds = cost
        summary.append({"Method": method, "Accuracy (%)": accuracy(prediction_lists[key], truths),
                        "Generation Calls": gc, "Judge Calls": jc, "Total LLM Calls": gc + jc,
                        "Avg Gen Tokens / Problem": gt / 50, "Avg Judge Tokens / Problem": jt / 50,
                        "Total Time (s)": seconds})
    ablation = []
    for strategy, penalty in [("min", None), ("product", None), ("step_penalty", 0.0), ("step_penalty", 0.5), ("step_penalty", 2.0)]:
        winners = [selected(r["candidates"][:5], strategy, 2.0 if penalty is None else penalty) for r in records]
        ablation.append({"Strategy": strategy, "Lambda": penalty,
                         "Accuracy (%)": accuracy([w["answer"] for w in winners], truths),
                         "Tie Rate (%)": 100.0 * sum(w["num_tied"] > 1 for w in winners) / 50})
    curve = []
    for n in range(1, 16):
        answers = [compute_majority_vote([c["answer"] for c in r["candidates"][:n]]) for r in records]
        tokens = sum(sum(c["num_tokens"] for c in r["candidates"][:n]) for r in records)
        curve.append({"N": n, "Accuracy (%)": accuracy(answers, truths), "Avg Gen Tokens / Problem": tokens / 50})
    assert curve[4]["Accuracy (%)"] == summary[1]["Accuracy (%)"]
    assert curve[14]["Accuracy (%)"] == summary[2]["Accuracy (%)"]
    OUTPUTS.mkdir(exist_ok=True)
    for name, value in [("results_summary.json", summary), ("aggregation_ablation.json", ablation), ("sc_scaling_curve.json", curve)]:
        (OUTPUTS / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    bonus_rows = [r for r in records if "prm_product_logprob" in r.get("predictions", {})]
    if len(bonus_rows) == 50:
        bonus_winners = [r["predictions"]["prm_product_logprob"] for r in records]
        probability_decisions = [(probability >= 0.5, score == 1.0)
            for r in records for c in r["candidates"][:5]
            for probability, score in zip(c["step_probs"], c["step_scores"])]
        bonus = {"Strategy": "product_logprob", "Accuracy (%)": accuracy(
                    [winner["answer"] for winner in bonus_winners], truths),
                 "Tie Rate (%)": 100.0 * sum(winner["num_tied"] > 1 for winner in bonus_winners) / 50,
                 "Probability Calls": sum(r["stage_metrics"]["bonus_probability_calls"] for r in records),
                 "Total Probability Time (s)": sum(r["stage_metrics"]["bonus_probability_seconds"] for r in records),
                 "Binary Probability Disagreements": sum(a != b for a, b in probability_decisions),
                 "Binary Probability Comparisons": len(probability_decisions),
                 "Tokenization Method": sorted({r["stage_metrics"]["bonus_tokenization_method"] for r in records})}
        (OUTPUTS / "bonus_logprob.json").write_text(json.dumps(bonus, indent=2) + "\n", encoding="utf-8")
    manifest = {"dataset_content_sha256": EXPECTED_CANONICAL_DATA_SHA256, "per_problem_sha256": sha256(RECORDS),
                "records": 50, "judge_calls": total_judge_calls, "physically_generated_sequences": 800,
                "validated_at_unix": time.time()}
    (OUTPUTS / "validation_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if JUDGE_INPUTS.exists():
        instrumentation = json.loads(JUDGE_INPUTS.read_text(encoding="utf-8"))
        assert len(instrumentation) == 50
        calls = [call for item in instrumentation for call in item["binary_verdict_calls"]]
        by_prefix = {}
        for call in calls:
            by_prefix.setdefault(str(call["step_index"] + 1), []).append(call["input_tokens"])
        input_summary = {
            "binary_verdict_calls": len(calls),
            "total_judge_input_tokens": sum(call["input_tokens"] for call in calls),
            "mean_judge_input_tokens_per_step": sum(call["input_tokens"] for call in calls) / len(calls),
            "mean_judge_input_tokens_per_problem": sum(call["input_tokens"] for call in calls) / 50,
            "total_judge_output_tokens": sum(call["output_tokens"] for call in calls),
            "mean_input_tokens_by_one_based_step_position": {
                key: sum(values) / len(values) for key, values in sorted(by_prefix.items(), key=lambda x: int(x[0]))},
            "bonus_probability_calls": sum(item["bonus_probability_calls"] for item in instrumentation),
            "note": "Bonus probability calls are reported separately and do not generate output tokens.",
        }
        (OUTPUTS / "judge_token_summary.json").write_text(json.dumps(input_summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", nargs="?", default="run",
                        choices=("run", "smoke", "validate", "greedy_check", "fresh"))
    args = parser.parse_args()
    if args.command == "validate": analyze_and_validate()
    elif args.command == "fresh": prepare_fresh_run()
    elif args.command == "greedy_check": run_greedy_compliance()
    else: run_benchmark(smoke=args.command == "smoke")


if __name__ == "__main__":
    main()
