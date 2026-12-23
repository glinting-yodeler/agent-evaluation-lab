import math
import copy
import sys

import pytest

import submission_adapter as adapter
from src.search import aggregate_path_score_probs
from src.prm_judge import score_path_with_probs
from src.search import run_prm_best_of_n


@pytest.mark.parametrize("text, expected", [
    ("Final Answer: -$5", -5),
    ("Final Answer: $-5", -5),
    ("Final Answer: $18", 18),
    ("Final Answer: 18.5", None),
    ("Final Answer: garbage", None),
    ("No delimiter: -$5", None),
])
def test_currency_sign_positions(text, expected):
    assert adapter.extract_answer(text) == expected


def test_prompt_strict_integer_final_line():
    prompt = adapter.format_step_prompt("What is 2+2?")
    assert "Final Answer:" in prompt and "exact integer answer" in prompt
    assert "currency symbols" in prompt and "LaTeX" in prompt


def test_probability_product_clamps_and_empty():
    assert aggregate_path_score_probs([]) == -1.0
    actual = aggregate_path_score_probs([1.0, 0.0, 0.5])
    assert math.isclose(actual, (1 - 1e-6) * 1e-6 * 0.5)
    with pytest.raises(ValueError):
        aggregate_path_score_probs([0.5], strategy="other")


def test_probability_scoring_with_fake_first_token_logits():
    torch = pytest.importorskip("torch")
    class Tokenizer:
        def encode(self, text, add_special_tokens=False):
            return [1] if text == " VALID" else [2]
        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            return "chat>"
        def __call__(self, text, return_tensors="pt"):
            return {"input_ids": torch.tensor([[4, 5]]),
                    "attention_mask": torch.tensor([[1, 1]])}
    class Model:
        device = "cpu"
        def __call__(self, input_ids, attention_mask):
            logits = torch.zeros((1, input_ids.shape[1], 6))
            logits[0, -1, 1] = 2.0
            logits[0, -1, 2] = 1.0
            return type("Output", (), {"logits": logits})()
    result = score_path_with_probs(Model(), Tokenizer(), "q", {"steps": ["2+2=4"]})
    assert result["tokenization_method"] == "first_token"
    assert result["probability_calls"] == 1
    assert result["step_probs"][0] == pytest.approx(0.7310586)


@pytest.mark.parametrize("text,expected", [
    ("Final Answer: 1/2", None),
    ("Final Answer: 12,34", None),
    ("Final Answer: 1e3", None),
    ("Final Answer: 18.0.0", None),
    ("Final Answer: 9007199254740993.00", 9007199254740993),
    ("Final Answer: 18.0000000000000001", None),
    ("Final Answer: 7\nFinal Answer: 1/2", None),
])
def test_complete_exact_answer_expression(text, expected):
    assert adapter.extract_answer(text) == expected


@pytest.mark.parametrize("text,expected", [
    ("Final Answer: **18** dollars", 18),
    ("Final Answer: 18 dollars/day", 18),
    ("Final Answer: 18 (units)", 18),
    ("Final Answer: 18$", 18),
    ("Final Answer: ~18", None),
    ("Final Answer: 18, rounded", None),
])
def test_safe_answer_decoration_and_units(text, expected):
    assert adapter.extract_answer(text) == expected


def test_empty_rationale_does_not_consume_next_line():
    raw = "Verdict: VALID\r\nRationale:\r\nVerdict: INVALID"
    assert adapter.parse_judge_decision(raw) == (1.0, "")
    assert adapter.parse_judge_decision("Verdict: VALID\nRationale: value 2.5 is sound. Next") == (1.0, "value 2.5 is sound.")


def test_prescored_candidates_are_rejudged_without_mutation():
    calls = []
    def judge(prompt):
        calls.append(prompt)
        return {"text": "Verdict: VALID\nRationale: fresh.", "num_tokens": 4}
    candidates = [{"steps": ["a", "b"], "answer": 1,
                   "step_scores": [-1.0], "rationales": ["stale"]}]
    before = copy.deepcopy(candidates)
    result = run_prm_best_of_n(question="q", candidates=candidates, judge_fn=judge)
    assert candidates == before and result["candidates"][0] is not candidates[0]
    assert len(calls) == result["judge_calls"] == 2
    assert result["judge_tokens"] == 8
    assert result["generation_calls"] == result["generated_tokens"] == 0
    assert result["candidates"][0]["step_scores"] == [1.0, 1.0]


def test_default_cli_runs_full_pipeline_without_models(monkeypatch):
    import run_all
    seen = []
    monkeypatch.setattr(run_all, "run_benchmark", lambda smoke=False: seen.append(smoke))
    monkeypatch.setattr(sys, "argv", ["run_all.py"])
    run_all.main()
    assert seen == [False]


def test_incompatible_resume_is_rejected(tmp_path, monkeypatch):
    import run_all
    provenance = tmp_path / "run_provenance.json"
    provenance.write_text('{"fingerprint_sha256":"stale"}', encoding="utf-8")
    monkeypatch.setattr(run_all, "PROVENANCE", provenance)
    with pytest.raises(RuntimeError, match="incompatible checkpoint"):
        run_all.verify_or_create_provenance(True)


def test_documented_post_run_fingerprint_is_accepted(tmp_path, monkeypatch):
    import json
    import run_all
    current = run_all.inference_fingerprint()["fingerprint_sha256"]
    provenance = tmp_path / "run_provenance.json"
    provenance.write_text(json.dumps({"fingerprint_sha256": "executed",
                                      "compatible_post_run_fingerprints": [current]}), encoding="utf-8")
    monkeypatch.setattr(run_all, "PROVENANCE", provenance)
    run_all.verify_or_create_provenance(True)
