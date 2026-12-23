"""TensorBoardとTuneのイベントファイルから値とステップを読み戻す。"""

from unittest.mock import Mock

import pytest
from ray.tune.logger import TBXLoggerCallback
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.utils.tensorboard import SummaryWriter

from kodoku.training.metrics import match_scalars
from kodoku.training.trainer import KODOKUTrainer


@pytest.mark.parametrize("tune", [False, True])
def test_event_files(tmp_path, tune):
    result = {
        "training_iteration": 4,
        "battle": {"matches_total": 8, "atk_win_rate": 0.75},
        "self_play": {"atk": {"score_rate": 0.8125}},
        "wolf": {"atk": {"effective_lr": 0.0001}},
    }
    if tune:
        logger = TBXLoggerCallback()
        trial = Mock(local_path=str(tmp_path), evaluated_params={})
        logger.log_trial_result(4, trial, result)
        logger.log_trial_end(trial)
    else:
        trainer = object.__new__(KODOKUTrainer)
        with SummaryWriter(str(tmp_path)) as trainer.writer:
            trainer.log_to_tensorboard(4, result)
    data = EventAccumulator(str(tmp_path)).Reload()
    for key, value in match_scalars(result):
        tag = "ray/tune/" + key if tune else key
        (event,) = data.Scalars(tag)
        assert event.step == 4 and event.value == pytest.approx(value)
    assert len(data.Tags()["scalars"]) == 4


def test_no_wolf_or_completed_matches():
    assert dict(match_scalars({"battle": {"matches_total": 0}, "self_play": {}})) == {
        "battle/matches_total": 0
    }
