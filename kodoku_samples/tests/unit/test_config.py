"""設定と自己対戦モードごとのマネージャー生成。"""

import pytest
from pydantic import ValidationError

from kodoku import config
from kodoku.config import Config, SelfPlayConfig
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
