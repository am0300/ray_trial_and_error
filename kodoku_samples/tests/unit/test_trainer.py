"""学習の公開入口、リソース管理とTensorBoard出力。"""

from unittest.mock import Mock

import pytest
from ray.tune.logger import TBXLoggerCallback
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.utils.tensorboard import SummaryWriter

from kodoku import algorithm, policy, runtime, trainer, tune_function
from kodoku.self_play import policy as current_policy
from kodoku.trainer import KODOKUTrainer, match_scalars


def test_existing_imports():
    assert callable(algorithm.get_algorithm_config)
    assert policy.FictitiousSelfPlayManager is current_policy.FictitiousSelfPlayManager
    assert runtime.ray_session is algorithm.ray_session
    assert callable(trainer.KODOKUTrainer)
    assert callable(tune_function.tune_function)


@pytest.mark.parametrize("existing", [True, False])
def test_session_cleanup_on_exception(monkeypatch, existing):
    ray = Mock()
    ray.is_initialized.return_value = existing
    monkeypatch.setattr(algorithm, "ray", ray)
    with pytest.raises(RuntimeError), algorithm.ray_session({"num_cpus": 1}):
        raise RuntimeError
    if existing:
        ray.init.assert_not_called()
        ray.shutdown.assert_not_called()
    else:
        ray.init.assert_called_once_with(num_cpus=1)
        ray.shutdown.assert_called_once_with()


def test_writer_failure_stops_algorithm(monkeypatch):
    config = Mock()
    monkeypatch.setattr(trainer, "get_algorithm_config", Mock(return_value=config))
    monkeypatch.setattr(algorithm, "ray", Mock())
    monkeypatch.setattr(trainer, "SummaryWriter", Mock(side_effect=OSError))
    with pytest.raises(OSError):
        trainer.KODOKUTrainer("unused", Mock(), Mock(), {}, {})
    config.build_algo.return_value.stop.assert_called_once_with()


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
