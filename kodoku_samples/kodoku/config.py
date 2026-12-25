"""学習・戦場・自己対戦の設定定義とYAMLの読み込み。"""

from pathlib import Path
from typing import Any, Literal, NotRequired, Self, TypedDict

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    PositiveFloat,
    PositiveInt,
    TypeAdapter,
    model_validator,
)


class Unit(BaseModel):
    """1エピソード中に変わらないユニットの諸元。"""

    model_config = ConfigDict(frozen=True, allow_inf_nan=False)
    name: str
    max_hp: PositiveFloat
    power: NonNegativeFloat
    range: PositiveFloat
    speed: NonNegativeFloat


class Config(BaseModel):
    """戦場の寸法、配置、両チームの諸元。距離は戦場座標系で指定する。"""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    battle_mode: Literal["asymmetric", "symmetric"] = "asymmetric"
    policy_sharing: Literal["team", "individual"] = "team"
    timelimit: PositiveInt = 500
    depth: PositiveFloat = 2.0
    width: PositiveFloat = 1.0
    atk_spawn_line: NonNegativeFloat = 1.5
    def_spawn_line: NonNegativeFloat = 0.5
    def_line: NonNegativeFloat = 0.5
    atk_num: PositiveInt = 4
    def_num: PositiveInt = 3
    atk_unit_hp: PositiveFloat = 1.0
    atk_unit_power: NonNegativeFloat = 0.1
    atk_unit_range: PositiveFloat = 0.1
    atk_unit_speed: NonNegativeFloat = 0.05
    def_unit_hp: PositiveFloat = 1.0
    def_unit_power: NonNegativeFloat = 0.1
    def_unit_range: PositiveFloat = 0.13
    def_unit_speed: NonNegativeFloat = 0.02
    render: bool = False
    render_delay_ms: PositiveInt = 1
    approach_reward_scale: NonNegativeFloat = 1.0
    physics_backend: Literal["numpy", "numba"] = "numpy"

    @model_validator(mode="after")
    def check_bounds(self) -> Self:
        """配置線と防衛線が戦場内にあることを検証する。"""
        if max(self.atk_spawn_line, self.def_spawn_line) > self.depth or (
            self.battle_mode == "asymmetric" and self.def_line >= self.depth
        ):
            raise ValueError("配置線は depth 以下、防衛線は depth 未満にしてください")
        return self

    @classmethod
    def from_dict(cls, config: dict[str, Any]) -> Self:
        """RLlib の EnvContext も通常の辞書と同じ条件で検証する。"""
        return cls.model_validate(config)


class TrainingConfig(TypedDict):
    """必須セクションを定義する。各セクション内の引数はRLlibが検証する。"""

    initial_weights: NotRequired[dict[str, str | None]]
    framework: str
    algorithm: str
    env_runners: dict[str, Any]
    evaluation: dict[str, Any]
    environment: dict[str, Any]
    debugging: dict[str, Any]
    training: dict[str, Any]
    rl_module: dict[str, Any]
    multi_agent: dict[str, Any]
    learners: dict[str, Any]


class _Settings(BaseModel):
    model_config = ConfigDict(
        extra="forbid", allow_inf_nan=False, frozen=True, strict=True
    )


class SelectionConfig(_Settings):
    """戦略の抽選方式。"""

    strategy: Literal["uniform"] = "uniform"


class StatisticsConfig(_Settings):
    """勝敗集計の直近試合数と引き分けの重み。"""

    window_size: PositiveInt = 100
    draw_score: float = Field(default=0.5, ge=0, le=1)


class WolfConfig(_Settings):
    """勝敗スコアに応じた学習率の倍率。"""

    enabled: bool = False
    metric: Literal["score_rate", "win_rate"] = "score_rate"
    min_episodes: PositiveInt = 20
    winning_threshold: float = Field(default=0.55, ge=0, le=1)
    losing_threshold: float = Field(default=0.45, ge=0, le=1)
    winning_lr_scale: PositiveFloat = 0.25
    neutral_lr_scale: PositiveFloat = 1.0
    losing_lr_scale: PositiveFloat = 1.0

    @model_validator(mode="after")
    def check_thresholds(self) -> Self:
        """勝勢と劣勢の判定が重ならないことを確認する。"""
        if self.losing_threshold >= self.winning_threshold:
            raise ValueError("losing_threshold は winning_threshold 未満にしてください")
        return self


class SelfPlayConfig(_Settings):
    """通常学習でも勝敗統計を取得する。"""

    mode: Literal["disabled", "self_play", "fictitious_self_play"] = "disabled"
    num_subpolicies: PositiveInt = 1
    history_limit: PositiveInt = 1000
    selection: SelectionConfig = SelectionConfig()
    statistics: StatisticsConfig = StatisticsConfig()
    wolf: WolfConfig = WolfConfig()

    @model_validator(mode="after")
    def check_options(self) -> Self:
        """矛盾したモードや履歴設定をRay起動前に拒否する。"""
        if self.mode != "fictitious_self_play" and self.num_subpolicies != 1:
            raise ValueError("複数戦略には fictitious_self_play が必要です")
        if self.statistics.window_size > self.history_limit:
            raise ValueError("window_size は history_limit 以下にしてください")
        if not self.wolf.enabled:
            return self
        if self.mode == "disabled":
            raise ValueError("WoLFには自己対戦が必要です")
        if self.wolf.min_episodes > self.statistics.window_size:
            raise ValueError("min_episodes は window_size 以下にしてください")
        return self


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
    unknown = train.keys() - TrainingConfig.__annotations__.keys()
    if unknown:
        raise ValueError(f"train_config.yaml: 未定義の設定 {sorted(unknown)}")
    simulation = _load_yaml(CONFIG_DIR / "simulation_config.yaml")
    Config.model_validate(simulation)
    return TypeAdapter(TrainingConfig).validate_python(train), simulation


def load_self_play_config() -> SelfPlayConfig:
    """自己対戦の設定を読み込む。従来の設定ディレクトリでは無効とする。"""
    path = CONFIG_DIR / "self_play_config.yaml"
    return (
        SelfPlayConfig.model_validate(_load_yaml(path))
        if path.exists()
        else SelfPlayConfig()
    )
