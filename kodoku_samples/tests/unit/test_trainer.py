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


def test_tune_individual_strategy_weights(tmp_path, monkeypatch):
    from kodoku.config import SelfPlayConfig, load_configs
    from kodoku.env import SimpleBattlefieldEnv
    from kodoku.self_play.callbacks import LogCallbacks

    monkeypatch.chdir(tmp_path)
    directory = tmp_path / "saved"
    directory.mkdir()
    (directory / "module_state.pkl").touch()
    train, sim = load_configs()
    sim["policy_sharing"] = "individual"
    train["initial_weights"] = {"atk0_1": "saved", "def0_0": None}
    train["multi_agent"]["policies_to_train"] = ["atk0_1"]
    options = SelfPlayConfig(mode="fictitious_self_play", num_subpolicies=2)
    tuner = Mock()
    tuner.return_value.fit.return_value.errors = []
    monkeypatch.setattr(tune_function.tune, "Tuner", tuner)
    monkeypatch.setattr(algorithm, "ray", Mock())
    tune_function.tune_function(
        "logs", SimpleBattlefieldEnv, LogCallbacks, train, sim, self_play_config=options
    )
    cfg = tuner.call_args.kwargs["param_space"]
    specs = cfg.rl_module_spec.rl_module_specs
    assert len(specs) == 2 * (sim["atk_num"] + sim["def_num"])
    assert {
        mid: spec.load_state_path for mid, spec in specs.items() if spec.load_state_path
    } == {"atk0_1": str(directory)}
    assert cfg.policies_to_train == ["atk0_1"]
    assert train["initial_weights"]["atk0_1"] == "saved"
