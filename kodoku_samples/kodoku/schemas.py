"""YAML の読み込み時に検証する設定とユニットの固定属性。"""

from typing import Any, Literal, Self, TypedDict

from pydantic import (
    BaseModel,
    ConfigDict,
    NonNegativeFloat,
    PositiveFloat,
    PositiveInt,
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
    share_policy: bool = False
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
