"""
src/prm_judge.py - PRM judge prompt construction, parsing, and step scoring.
"""
import re
from typing import Any, Callable

JudgeFn = Callable[[str], dict]
# judge_fn(judge_prompt) -> {"text": str, "num_tokens": int}


def build_prm_judge_prompt(question: str, preceding_steps: list[str], current_step: str) -> str:
    """
    Builds the verification prompt for the PRM judge to classify current_step
    as VALID or INVALID given the problem question and preceding_steps.
    
    Judge Semantics (Local Validity):
    The judge evaluates current_step ASSUMING ALL PRECEDING STEPS ARE CORRECT.
    A step is VALID if its arithmetic is sound and it follows logically from the
    problem statement plus preceding steps as written. An error in an earlier step
    does NOT make subsequent steps invalid by itself.
    
    Autograder Literal Checks:
    - Preceding steps are rendered as 'Step 1: <text>', 'Step 2: <text>', ... in order.
    - The current step is rendered with the label 'Current Step:'.
    - The prompt contains the phrase 'assume all preceding steps are correct' (case-insensitive).
    - The prompt contains the literal strings 'Verdict: VALID', 'Verdict: INVALID', and 'Rationale:'.
    - With an empty preceding_steps list, the prompt states '(no preceding steps)'.
    """
    history = "\n".join(f"Step {i}: {step}" for i, step in enumerate(preceding_steps, 1))
    if not history:
        history = "(no preceding steps)"
    return f"""Evaluate only the local validity of the Current Step for the math problem below.
Assume all preceding steps are correct, even if you notice an earlier error. Mark the current step VALID only if its arithmetic is sound and it follows logically from the problem and the preceding steps as written. Do not judge the final answer or later consequences.

Problem: {question}

Preceding Steps:
{history}

Current Step: {current_step}

Reply in exactly one of these forms:
Verdict: VALID
Rationale: <brief local-validity reason>

Verdict: INVALID
Rationale: <brief local-validity reason>"""


def parse_judge_decision(judge_output: str) -> tuple[float, str]:
    r"""
    Parses the judge model's raw text completion into (score, rationale).
    
    Rules:
      1. If a line matches /verdict\s*:\s*\**\s*(VALID|INVALID)\b/i, use it.
         If several exist, use the first.
      2. Otherwise, if standalone word INVALID or phrase 'NOT VALID' appears
         (case-insensitive, word boundaries) -> -1.0.
      3. Otherwise, if standalone word VALID appears -> +1.0.
      4. Otherwise -> -1.0 (unparseable defaults to INVALID).
      
    Warning: A naive '"VALID" in text' check is wrong because "INVALID" contains "VALID".
    
    Rationale: Text after 'Rationale:' up to the first sentence end (".", "!", or "?"
    followed by whitespace or end of string, so decimals like "2.5" are not split),
    or a newline, whichever comes first, stripped. If absent, returns empty string "".
    """
    text = judge_output if isinstance(judge_output, str) else ""
    explicit = re.search(r"verdict\s*:\s*\**\s*(VALID|INVALID)\b", text, re.I)
    if explicit:
        score = 1.0 if explicit.group(1).upper() == "VALID" else -1.0
    elif re.search(r"\b(?:INVALID|NOT\s+VALID)\b", text, re.I):
        score = -1.0
    elif re.search(r"\bVALID\b", text, re.I):
        score = 1.0
    else:
        score = -1.0
    rationale = ""
    marker = re.search(r"rationale\s*:[ \t]*", text, re.I)
    if marker:
        rest = text[marker.end():]
        newline = re.search(r"[\r\n]", rest)
        sentence = re.search(r"(?<!\d)[.!?](?=\s|$)|(?<=\d)[!?](?=\s|$)|(?<=\d)\.(?!\d)(?=\s|$)", rest)
        ends = [m.start() + 1 for m in (newline, sentence) if m]
        rationale = rest[:min(ends) if ends else len(rest)].strip()
    return score, rationale


def score_path(
    judge_model: Any = None, 
    judge_tokenizer: Any = None, 
    question: str = "", 
    candidate: dict[str, Any] | None = None, 
    judge_fn: JudgeFn | None = None
) -> dict[str, Any]:
    """
    Sequentially scores each step in candidate["steps"] using judge_fn.
    Step t is judged with preceding_steps = steps[:t].
    
    The student's code MUST call build_prm_judge_prompt to build the string passed to judge_fn,
    and MUST call parse_judge_decision on the returned text.
    
    Returns:
      step_scores, rationales, judge_calls, judge_tokens
    """
    if candidate is None:
        candidate = {}
    steps = candidate.get("steps", [])
    if not isinstance(steps, list):
        raise ValueError("candidate['steps'] must be a list")
    if judge_fn is None:
        if judge_model is None or judge_tokenizer is None:
            raise ValueError("judge_model and judge_tokenizer are required when judge_fn is not supplied")
        from .utils import make_hf_judge_fn
        judge_fn = make_hf_judge_fn(judge_model, judge_tokenizer)
    scores, rationales, raw_outputs = [], [], []
    tokens = 0
    for index, step in enumerate(steps):
        prompt = build_prm_judge_prompt(question, steps[:index], step)
        output = judge_fn(prompt)
        raw = str(output.get("text", ""))
        score, rationale = parse_judge_decision(raw)
        scores.append(score); rationales.append(rationale); raw_outputs.append(raw)
        tokens += int(output.get("num_tokens", 0))
    return {"step_scores": scores, "rationales": rationales,
            "judge_calls": len(steps), "judge_tokens": tokens,
            "raw_judge_outputs": raw_outputs}


def score_path_with_probs(
    judge_model: Any,
    judge_tokenizer: Any,
    question: str,
    candidate: dict[str, Any],
) -> dict[str, Any]:
    """Score steps with normalized VALID/INVALID continuation probabilities.

    The assistant context ends in ``Verdict:``.  If the first tokens of `` VALID``
    and `` INVALID`` differ, their next-token logits are normalized directly.
    Otherwise, full continuation log-probabilities are compared.  This function
    is separate from ``score_path`` so the mandatory binary contract is unchanged.
    """
    import torch

    steps = candidate.get("steps", [])
    valid_ids = judge_tokenizer.encode(" VALID", add_special_tokens=False)
    invalid_ids = judge_tokenizer.encode(" INVALID", add_special_tokens=False)
    if not valid_ids or not invalid_ids:
        raise ValueError("judge tokenizer produced an empty verdict continuation")

    def sequence_logprob(input_ids, attention_mask, continuation):
        total = torch.zeros((), device=input_ids.device, dtype=torch.float32)
        ids, mask = input_ids, attention_mask
        for token_id in continuation:
            output = judge_model(input_ids=ids, attention_mask=mask)
            log_probs = torch.log_softmax(output.logits[:, -1, :].float(), dim=-1)
            total = total + log_probs[0, token_id]
            next_id = torch.tensor([[token_id]], device=ids.device, dtype=ids.dtype)
            ids = torch.cat([ids, next_id], dim=1)
            mask = torch.cat([mask, torch.ones_like(next_id)], dim=1)
        return total

    probabilities = []
    method = "first_token" if valid_ids[0] != invalid_ids[0] else "full_sequence"
    with torch.no_grad():
        for index, step in enumerate(steps):
            raw_prompt = build_prm_judge_prompt(question, steps[:index], step)
            formatted = judge_tokenizer.apply_chat_template(
                [{"role": "user", "content": raw_prompt}],
                tokenize=False,
                add_generation_prompt=True,
            ) + "Verdict:"
            inputs = judge_tokenizer(formatted, return_tensors="pt")
            inputs = {key: value.to(judge_model.device) for key, value in inputs.items()}
            attention = inputs.get("attention_mask", torch.ones_like(inputs["input_ids"]))
            if method == "first_token":
                logits = judge_model(**inputs).logits[0, -1, :].float()
                pair = torch.stack([logits[valid_ids[0]], logits[invalid_ids[0]]])
                probability = torch.softmax(pair, dim=0)[0]
            else:
                valid_lp = sequence_logprob(inputs["input_ids"], attention, valid_ids)
                invalid_lp = sequence_logprob(inputs["input_ids"], attention, invalid_ids)
                probability = torch.softmax(torch.stack([valid_lp, invalid_lp]), dim=0)[0]
            probabilities.append(float(probability.item()))
    return {"step_probs": probabilities, "probability_calls": len(steps),
            "tokenization_method": method,
            "valid_token_ids": list(valid_ids), "invalid_token_ids": list(invalid_ids)}
