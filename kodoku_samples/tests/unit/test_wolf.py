"""WoLFの境界値、基準学習率の更新とLearner間の同期。"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from kodoku.config import WolfConfig
from kodoku.self_play.wolf import WolfLearner, lr_scale, update_learners


@pytest.mark.parametrize(
    ("score", "expected"), [(0, 1.5), (0.45, 1.5), (0.5, 1), (0.55, 0.25), (1, 0.25)]
)
def test_thresholds(score, expected):
    config = WolfConfig(enabled=True, losing_lr_scale=1.5)
    assert lr_scale(config, {"window_matches": 19, "score_rate": score}) == 1
    assert lr_scale(config, {"window_matches": 20, "score_rate": score}) == expected


def test_metric_and_disabled():
    values = {"window_matches": 20, "score_rate": 1, "win_rate": 0}
    assert lr_scale(WolfConfig(), values) == 1
    assert (
        lr_scale(WolfConfig(enabled=True, metric="win_rate", losing_lr_scale=2), values)
        == 2
    )


def test_schedule_and_broadcast():
    learners = []
    for _ in range(2):
        opt = SimpleNamespace(param_groups=[{}])
        WolfLearner._set_optimizer_lr(opt, 0.0004)
        learner = object.__new__(WolfLearner)
        learner.get_optimizers_for_module = Mock(return_value=[("default", opt)])
        learners.append(learner)

    def foreach(fn):
        return [
            SimpleNamespace(ok=True, get=Mock(return_value=fn(learner)))
            for learner in learners
        ]

    group = SimpleNamespace(foreach_learner=foreach)
    for _ in range(3):
        assert update_learners(group, {"atk": 0.25})["atk"]["effective_lr"] == 0.0001
    for learner in learners:
        opt = learner.get_optimizers_for_module("atk")[0][1]
        WolfLearner._set_optimizer_lr(opt, 0.0002)
        assert opt.param_groups[0]["lr"] == 0.00005
    assert update_learners(group, {"atk": 1.5})["atk"]["effective_lr"] == pytest.approx(
        0.0003
    )


def test_no_learner_responses():
    group = SimpleNamespace(foreach_learner=lambda fn: [])
    with pytest.raises(RuntimeError, match="応答"):
        update_learners(group, {"atk": 1})


def test_inconsistent_learner_rates():
    responses = [
        SimpleNamespace(ok=True, get=Mock(return_value={"atk": {"effective_lr": lr}}))
        for lr in (0.001, 0.002)
    ]
    group = SimpleNamespace(foreach_learner=lambda fn: responses)
    with pytest.raises(RuntimeError, match="一致"):
        update_learners(group, {"atk": 1})


def test_surface_learner_error():
    response = SimpleNamespace(ok=False, get=Mock(return_value=ValueError("optimizer")))
    group = SimpleNamespace(foreach_learner=lambda fn: [response])
    with pytest.raises(ValueError, match="optimizer"):
        update_learners(group, {"atk": 1})
