"""
src/generation.py - Prompt formatting and baseline generation routines.
"""
from time import perf_counter
from typing import Any, Callable

from .extraction import extract_answer, parse_steps

GenerateFn = Callable[[str, int, dict], list[dict]]
# generate_fn(raw_prompt, num_samples, gen_kwargs) -> list of {"text": str, "num_tokens": int}
# gen_kwargs carries do_sample/temperature/top_p/top_k/repetition_penalty/max_new_tokens


def format_step_prompt(question: str) -> str:
    """
    Formats the raw problem question into a prompt that instructs the 
    model to emit numbered steps ('Step 1: ...') and 'Final Answer: <int>'.
    
    Returns a raw instruction string (no chat template applied).
    """
    return f"""Solve the following grade-school mathematics problem. The benchmark guarantees an exact integer answer.
Use consecutive numbered lines in this plain-text form: Step k: <the actual deduction or evaluated arithmetic>.
Every step must do the stated work. Never output a planning-only line such as "Calculate the total" without calculating it, and never use a literal "Reasoning" heading.

Illustrative format example for a different problem:
Step 1: Two groups of three objects contain 2 * 3 = 6 objects.
Step 2: Removing one object leaves 6 - 1 = 5 objects.
Final Answer: 5

The example is only a format illustration. Solve the actual problem below and do not copy its quantities or answer.
The exact token sequence Final Answer: must occur once, on the last line, with nothing after that line.
Before sending the response, perform this mandatory format check: the last line begins with Final Answer:, then contains exactly one integer and nothing else.
If your calculation gives a fraction or decimal, recheck the reasoning because the requested answer is an integer.
Never place words, units, currency symbols, commas, decimal points, Markdown, LaTeX, or boxed notation on the final line.
Do not use Markdown headings, bullet points, or LaTeX anywhere.

Problem: {question}

Mandatory final check: do not stop after the last Step line. Append one separate line exactly formatted as Final Answer: <integer>.
If a tentative result is a decimal or fraction, redo the calculation with exact quantities until you obtain the benchmark's integer answer; never put a decimal or fraction on the final line.
Write no words, units, currency symbols, commas, decimal points, or text after the final integer."""


def compute_majority_vote(answers: list[int | None]) -> int | None:
    """
    Given a list of extracted answers, returns the majority answer.
    Ignores None values. Breaks ties deterministically in favor of the answer
    that appeared earliest in the list.
    """
    counts: dict[int, int] = {}
    first: dict[int, int] = {}
    for index, answer in enumerate(answers):
        if answer is None:
            continue
        counts[answer] = counts.get(answer, 0) + 1
        first.setdefault(answer, index)
    if not counts:
        return None
    return min(counts, key=lambda answer: (-counts[answer], first[answer]))


def run_greedy(
    model: Any = None, 
    tokenizer: Any = None, 
    question: str = "", 
    generate_fn: GenerateFn | None = None
) -> dict[str, Any]:
    """
    Executes greedy decoding for a single question.
    Calls generate_fn with num_samples=1 and gen_kwargs containing do_sample=False,
    temperature=None, top_p=None, top_k=None.
    
    Returns:
      prompt, completion, steps, answer, generation_calls, generated_tokens, time_seconds
    """
    if generate_fn is None:
        if model is None or tokenizer is None:
            raise ValueError("model and tokenizer are required when generate_fn is not supplied")
        from .utils import make_hf_generate_fn
        generate_fn = make_hf_generate_fn(model, tokenizer)
    prompt = format_step_prompt(question)
    started = perf_counter()
    outputs = generate_fn(prompt, 1, {
        "do_sample": False, "temperature": None, "top_p": None,
        "top_k": None, "max_new_tokens": 512,
    })
    if len(outputs) != 1:
        raise ValueError("generate_fn must return exactly one greedy completion")
    completion = str(outputs[0].get("text", ""))
    return {"prompt": prompt, "completion": completion,
            "steps": parse_steps(completion), "answer": extract_answer(completion),
            "generation_calls": 1, "generated_tokens": int(outputs[0].get("num_tokens", 0)),
            "time_seconds": float(perf_counter() - started)}


def run_self_consistency(
    model: Any = None, 
    tokenizer: Any = None, 
    question: str = "", 
    n: int = 5, 
    temperature: float = 0.7, 
    generate_fn: GenerateFn | None = None
) -> dict[str, Any]:
    """
    Samples n diverse reasoning trajectories and aggregates candidate answers via majority vote.
    
    Returns:
      candidates [each: completion, steps, answer, num_tokens], answer, 
      generation_calls, generated_tokens, time_seconds
    """
    if not isinstance(n, int) or isinstance(n, bool) or n < 0:
        raise ValueError("n must be a nonnegative integer")
    if generate_fn is None:
        if model is None or tokenizer is None:
            raise ValueError("model and tokenizer are required when generate_fn is not supplied")
        from .utils import make_hf_generate_fn
        generate_fn = make_hf_generate_fn(model, tokenizer)
    started = perf_counter()
    prompt = format_step_prompt(question)
    outputs = generate_fn(prompt, n, {
        "do_sample": True, "temperature": temperature, "top_p": 1.0,
        "top_k": 0, "repetition_penalty": 1.0, "max_new_tokens": 512,
    }) if n else []
    if len(outputs) != n:
        raise ValueError(f"generate_fn returned {len(outputs)} completions; expected {n}")
    candidates = []
    for output in outputs:
        completion = str(output.get("text", ""))
        candidates.append({"completion": completion, "steps": parse_steps(completion),
                           "answer": extract_answer(completion),
                           "num_tokens": int(output.get("num_tokens", 0))})
    return {"candidates": candidates,
            "answer": compute_majority_vote([candidate["answer"] for candidate in candidates]),
            "generation_calls": n,
            "generated_tokens": sum(candidate["num_tokens"] for candidate in candidates),
            "time_seconds": float(perf_counter() - started)}
