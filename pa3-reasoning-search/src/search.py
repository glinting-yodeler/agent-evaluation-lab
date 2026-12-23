"""
src/search.py - Path aggregation, Best-of-N search, and compute-matched search.
"""
import math
from time import perf_counter
from typing import Any, Callable

from .generation import compute_majority_vote, run_self_consistency
from .prm_judge import score_path

GenerateFn = Callable[[str, int, dict], list[dict]]
JudgeFn = Callable[[str], dict]


def aggregate_path_score(
    step_scores: list[float], 
    strategy: str = "min", 
    penalty_lambda: float = 2.0
) -> float:
    """
    Aggregates a list of step scores (+1.0 or -1.0) into a scalar trajectory score.
    
    Rules:
      - An empty list returns -1.0 for every strategy.
      - 'min': min(step_scores).
      - 'product': p_t = clamp((r_t + 1)/2, 0.01, 0.99); returns the raw product.
      - 'step_penalty': mean(step_scores) - penalty_lambda * count(r_t == -1.0).
      - An unknown strategy raises ValueError.
    """
    if strategy not in {"min", "product", "step_penalty"}:
        raise ValueError(f"unknown aggregation strategy: {strategy}")
    if not step_scores:
        return -1.0
    if strategy == "min":
        return float(min(step_scores))
    if strategy == "product":
        return float(math.prod(min(0.99, max(0.01, (score + 1.0) / 2.0)) for score in step_scores))
    return float(sum(step_scores) / len(step_scores) - penalty_lambda * sum(score == -1.0 for score in step_scores))


def aggregate_path_score_probs(
    step_probs: list[float], strategy: str = "product_logprob"
) -> float:
    """Return the raw product of continuous validity probabilities."""
    if strategy != "product_logprob":
        raise ValueError(f"unknown probability aggregation strategy: {strategy}")
    if not step_probs:
        return -1.0
    return float(math.prod(min(1.0 - 1e-6, max(1e-6, float(value))) for value in step_probs))


def select_best_path_probs(candidate_paths: list[dict[str, Any]]) -> dict[str, Any]:
    """Continuous-probability selection with mandatory eligibility/tie semantics."""
    if not candidate_paths:
        raise ValueError("candidate_paths must not be empty")
    scored = [(index, candidate, aggregate_path_score_probs(candidate.get("step_probs", [])))
              for index, candidate in enumerate(candidate_paths)]
    has_answer = any(candidate.get("answer") is not None for candidate in candidate_paths)
    eligible = [item for item in scored if not has_answer or item[1].get("answer") is not None]
    maximum = max(item[2] for item in eligible)
    tied = [item for item in eligible if math.isclose(item[2], maximum, rel_tol=0.0, abs_tol=1e-9)]
    vote = compute_majority_vote([item[1].get("answer") for item in tied])
    chosen = next((item for item in tied if item[1].get("answer") == vote), tied[0]) if vote is not None else tied[0]
    result = dict(chosen[1])
    result.update(path_score=float(chosen[2]), num_tied=len(tied))
    return result


def select_best_path(
    candidate_paths: list[dict[str, Any]], 
    aggregation_strategy: str = "min", 
    penalty_lambda: float = 2.0
) -> dict[str, Any]:
    """
    Selects the winning candidate path from candidate_paths.
    
    Input Dictionary Contract:
      Each candidate dictionary in candidate_paths must contain 'step_scores' (list[float])
      and 'answer' (int | None). Any other keys present in the candidate dictionary
      are passed through unchanged in the returned copy.
    
    Selection & Tie-Breaking Rules:
      1. Compute path_score for each candidate with aggregate_path_score.
         A candidate with an empty step_scores list gets -1.0.
      2. Eligibility: if at least one candidate has a non-None answer, candidates
         with answer=None are excluded. If all answers are None, all remain eligible.
      3. Find maximum path_score among eligible candidates (tolerance 1e-9).
         The tied set is all eligible candidates within tolerance of the maximum.
      4. If the tied set has more than one candidate, compute compute_majority_vote
         over their answers. Return the lowest-index candidate in the tied set whose
         answer equals the vote. If the vote is None, return the lowest-index tied candidate.
      5. Returns a shallow COPY of the chosen dict with two added keys:
         'path_score' (float) and 'num_tied' (int, size of the tied set).
         Does not mutate the inputs.
    """
    if not candidate_paths:
        raise ValueError("candidate_paths must not be empty")
    scored = [(i, candidate, aggregate_path_score(candidate.get("step_scores", []), aggregation_strategy, penalty_lambda))
              for i, candidate in enumerate(candidate_paths)]
    has_answer = any(candidate.get("answer") is not None for candidate in candidate_paths)
    eligible = [item for item in scored if not has_answer or item[1].get("answer") is not None]
    maximum = max(item[2] for item in eligible)
    tied = [item for item in eligible if math.isclose(item[2], maximum, rel_tol=0.0, abs_tol=1e-9)]
    vote = compute_majority_vote([item[1].get("answer") for item in tied])
    chosen = next((item for item in tied if item[1].get("answer") == vote), tied[0]) if vote is not None else tied[0]
    result = dict(chosen[1])
    result.update(path_score=float(chosen[2]), num_tied=len(tied))
    return result


def run_prm_best_of_n(
    model: Any = None, 
    judge_model: Any = None, 
    gen_tokenizer: Any = None, 
    judge_tokenizer: Any = None, 
    question: str = "", 
    n: int = 5, 
    aggregation_strategy: str = "min", 
    penalty_lambda: float = 2.0, 
    candidates: list[dict[str, Any]] | None = None, 
    generate_fn: GenerateFn | None = None, 
    judge_fn: JudgeFn | None = None
) -> dict[str, Any]:
    """
    Executes PRM-guided Best-of-N search over reasoning trajectories.
    
    If candidates is provided (shared candidate pool), does NOT sample new candidates
    (generation_calls = 0, generated_tokens = 0). Provided candidates use the
    run_self_consistency candidate format (at minimum 'steps' and 'answer').
    Otherwise, samples n candidates using run_self_consistency.
    
    Scores each candidate's steps using score_path.
    Selects the winning candidate via select_best_path.
    
    Returns:
      selected, answer, candidates [each augmented with step_scores, rationales],
      generation_calls, judge_calls, generated_tokens, judge_tokens, time_seconds
    """
    started = perf_counter()
    if candidates is None:
        generated = run_self_consistency(model, gen_tokenizer, question, n, 0.7, generate_fn)
        pool = generated["candidates"]
        generation_calls = generated["generation_calls"]
        generated_tokens = generated["generated_tokens"]
    else:
        pool = candidates
        generation_calls = generated_tokens = 0
    augmented, judge_calls, judge_tokens = [], 0, 0
    for candidate in pool:
        copy = dict(candidate)
        judged = score_path(judge_model, judge_tokenizer, question, candidate, judge_fn)
        copy.update(step_scores=judged["step_scores"], rationales=judged["rationales"])
        if "raw_judge_outputs" in judged:
            copy["raw_judge_outputs"] = judged["raw_judge_outputs"]
        augmented.append(copy)
        judge_calls += judged["judge_calls"]
        judge_tokens += judged["judge_tokens"]
    selected = select_best_path(augmented, aggregation_strategy, penalty_lambda)
    return {"selected": selected, "answer": selected.get("answer"), "candidates": augmented,
            "generation_calls": generation_calls, "judge_calls": judge_calls,
            "generated_tokens": generated_tokens, "judge_tokens": judge_tokens,
            "time_seconds": float(perf_counter() - started)}


def run_compute_matched_self_consistency(
    model: Any = None, 
    tokenizer: Any = None, 
    question: str = "", 
    target_calls: int = 15, 
    temperature: float = 0.7, 
    existing_candidates: list[dict[str, Any]] | None = None, 
    generate_fn: GenerateFn | None = None
) -> dict[str, Any]:
    """
    Executes compute-matched Self-Consistency aggregating target_calls paths.
    If existing_candidates are supplied, samples only the deficit:
    target_calls - len(existing_candidates). Returned candidates = existing_candidates followed by new samples, in sampling order.
    
    Returns:
      candidates, answer, generation_calls (new samples only), total_samples,
      generated_tokens (new samples only), time_seconds
    """
    if not isinstance(target_calls, int) or isinstance(target_calls, bool) or target_calls < 0:
        raise ValueError("target_calls must be a nonnegative integer")
    started = perf_counter()
    existing = list(existing_candidates or [])
    deficit = max(0, target_calls - len(existing))
    if deficit:
        new = run_self_consistency(model, tokenizer, question, deficit, temperature, generate_fn)
        new_candidates = new["candidates"]
        generated_tokens = new["generated_tokens"]
    else:
        new_candidates, generated_tokens = [], 0
    pool = existing + new_candidates
    return {"candidates": pool,
            "answer": compute_majority_vote([candidate.get("answer") for candidate in pool]),
            "generation_calls": deficit, "total_samples": len(pool),
            "generated_tokens": generated_tokens,
            "time_seconds": float(perf_counter() - started)}
