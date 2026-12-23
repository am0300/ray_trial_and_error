"""学習とシミュレーションの設定を読み込む。"""

from pathlib import Path
from typing import Any

import yaml
from pydantic import TypeAdapter

from kodoku.schemas import Config, TrainingConfig

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError(f"{path}: 設定のトップレベルにはマッピングが必要です。")
    return config


def load_configs() -> tuple[TrainingConfig, dict[str, Any]]:
    """学習設定とシミュレーション設定を毎回新しい辞書で返す。"""
    train = _load_yaml(CONFIG_DIR / "train_config.yaml")
    unknown = train.keys() - TrainingConfig.__required_keys__
    if unknown:
        raise ValueError(f"train_config.yaml: 未定義の設定 {sorted(unknown)}")
    simulation = _load_yaml(CONFIG_DIR / "simulation_config.yaml")
    Config.model_validate(simulation)
    return TypeAdapter(TrainingConfig).validate_python(train), simulation
