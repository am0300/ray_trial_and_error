"""設定と自己対戦モードごとのマネージャー生成。"""

import pytest
from pydantic import ValidationError

from kodoku import config
from kodoku.algorithm import get_algorithm_config
from kodoku.config import Config, SelfPlayConfig
from kodoku.env import SimpleBattlefieldEnv
from kodoku.self_play.callbacks import LogCallbacks
from kodoku.self_play.policy import SelfPlayManager, create_manager


@pytest.mark.parametrize(
    "settings",
    [
        {"atk_num": 0},
        {"def_line": 2},
        {"width": float("nan")},
        {"atk_spawn_line": 3},
        {"atk_unit_range": 0},
        {"typo": 1},
    ],
)
def test_invalid_simulation(settings):
    with pytest.raises(ValidationError):
        Config.model_validate(settings)


def test_unknown_train_key(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CONFIG_DIR", tmp_path)
    (tmp_path / "train_config.yaml").write_text("typo: 1", encoding="utf-8")
    with pytest.raises(ValueError, match="typo"):
        config.load_configs()


@pytest.mark.parametrize(
    "options",
    [
        {"mode": "other"},
        {"mode": "self_play", "num_subpolicies": 2},
        {"num_subpolicies": 0},
        {"selection": {"strategy": "invalid"}},
        {"statistics": {"draw_score": 1.1}},
        {"history_limit": 99},
        {"wolf": {"enabled": True}},
        {"wolf": {"winning_threshold": 0.45}},
        {"mode": "self_play", "wolf": {"enabled": True, "min_episodes": 101}},
        {"wolf": {"losing_lr_scale": float("inf")}},
        {"wolf": {"neutral_lr_scale": 0}},
        {"typo": True},
    ],
)
def test_invalid(options):
    with pytest.raises(ValidationError):
        SelfPlayConfig.model_validate(options)


def test_manager():
    assert create_manager(SelfPlayConfig()) is None
    single = SelfPlayConfig(mode="self_play", history_limit=120)
    manager = create_manager(single)
    assert isinstance(manager, SelfPlayManager)
    assert manager.match_results[0][0].maxlen == 120
    multiple = SelfPlayConfig(mode="fictitious_self_play", num_subpolicies=3)
    assert create_manager(multiple).get_policy_mapping_list("atk") == [
        "atk_0",
        "atk_1",
        "atk_2",
    ]


@pytest.mark.parametrize(
    "invalid",
    [
        {"share_policy": True},
        {"share_policy": False},
        {"policy_sharing": "all"},
        {"policy_sharing": True},
    ],
)
def test_unsupported_sharing(invalid):
    with pytest.raises(ValidationError):
        Config.model_validate(invalid)


@pytest.mark.parametrize(
    "module,source,error",
    [
        ("common", None, ValueError),
        ("atk0", None, ValueError),
        ("atk", "", ValueError),
        ("atk", "missing", FileNotFoundError),
        ("atk", ".", ValueError),
    ],
)
def test_invalid_weight_source(module, source, error, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    train, sim = config.load_configs()
    train["initial_weights"] = {module: source}
    with pytest.raises(error, match="initial_weights"):
        get_algorithm_config(train, SimpleBattlefieldEnv, sim, LogCallbacks)


@pytest.mark.parametrize("targets", [[], ["atk0"], "atk"])
def test_invalid_trainable_modules(targets):
    train, sim = config.load_configs()
    train["multi_agent"]["policies_to_train"] = targets
    with pytest.raises(ValueError, match="policies_to_train"):
        get_algorithm_config(train, SimpleBattlefieldEnv, sim, LogCallbacks)
