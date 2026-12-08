import pytest

from math_training.qwen_ppo_trial import summarize_ppo_logs


def test_ppo_trial_requires_finite_diagnostics():
    row = {
        "objective/scores": 0.2,
        "objective/kl": 0.1,
        "policy/approxkl_avg": 0.01,
        "loss/policy_avg": -0.01,
        "loss/value_avg": 0.3,
    }
    assert summarize_ppo_logs([row, {**row, "objective/scores": 0.4}])["objective/scores"] == {"first": 0.2, "last": 0.4, "min": 0.2, "max": 0.4}
    with pytest.raises(ValueError, match="nonfinite"):
        summarize_ppo_logs([{**row, "objective/kl": float("nan")}])
