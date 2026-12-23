"""設定の入力ミスを学習開始前に検出する。"""

import pytest
from pydantic import ValidationError

from kodoku import config_loader
from kodoku.schemas import Config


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
    monkeypatch.setattr(config_loader, "CONFIG_DIR", tmp_path)
    (tmp_path / "train_config.yaml").write_text("typo: 1", encoding="utf-8")
    with pytest.raises(ValueError, match="typo"):
        config_loader.load_configs()
