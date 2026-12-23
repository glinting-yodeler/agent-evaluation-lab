import copy
import pytest
import submission_adapter as adapter


def test_last_malformed_final_answer_does_not_fall_back():
    assert adapter.extract_answer("Final Answer: 7\nFinal Answer: unknown") is None


def test_multiline_steps_and_no_invented_step():
    text = "### Step 1: first line\ncontinued line\n**Step 2:** done\nFinal Answer: 4"
    assert adapter.parse_steps(text) == ["first line\ncontinued line", "done"]
    assert adapter.parse_steps("A free-form paragraph. Final Answer: 4") == []


def test_unknown_empty_aggregation_still_raises():
    with pytest.raises(ValueError):
        adapter.aggregate_path_score([], "unknown")


def test_selection_tolerance_and_nonmutation():
    candidates = [{"answer": 1, "step_scores": [1.0]}, {"answer": 2, "step_scores": [1.0]}]
    original = copy.deepcopy(candidates)
    result = adapter.select_best_path(candidates)
    assert result["answer"] == 1 and result["num_tied"] == 2
    assert candidates == original and result is not candidates[0]


def test_compute_matched_oversize_pool_does_not_generate():
    existing = [{"answer": i, "steps": [], "completion": "", "num_tokens": 0} for i in range(4)]
    def forbidden(*args):
        raise AssertionError("generator called")
    result = adapter.run_compute_matched_self_consistency(
        question="x", target_calls=2, existing_candidates=existing, generate_fn=forbidden)
    assert result["generation_calls"] == 0 and result["total_samples"] == 4
