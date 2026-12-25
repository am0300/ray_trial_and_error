"""陣営ごとの初期重みを、方策IDとパラメータ名で識別して保存する。"""

from collections.abc import Callable
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from ray.rllib.algorithms.algorithm import Algorithm
from ray.rllib.core import (
    COMPONENT_LEARNER,
    COMPONENT_LEARNER_GROUP,
    COMPONENT_RL_MODULE,
)

type Weights = dict[str, dict[str, np.ndarray]]
_TEAMS = ("atk", "def")


def save_team_weights(algorithm: Algorithm, path: str | Path, team: str) -> Path:
    """指定陣営の全戦略と価値関数を含む、単一のNPZを作る。"""
    target = Path(path).resolve()
    if team not in _TEAMS or target.suffix != ".npz":
        raise ValueError("陣営は atk または def、保存先は .npz を指定してください")
    ids = sorted(mid for mid in algorithm.config.policies if mid.startswith(team))
    if not ids:
        raise ValueError(f"{team} の方策がありません")
    weights = algorithm.get_weights(ids)
    arrays = {
        f"{mid}/{key}": value for mid in ids for key, value in weights[mid].items()
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    # 書き込み失敗で直前の重みを壊さないよう同じファイルシステム内で置換する。
    with TemporaryDirectory(dir=target.parent) as tmp:
        output = Path(tmp) / target.name
        np.savez(output, team=team, **arrays)
        output.replace(target)
    return target


def initial_weights_callback(
    sources: dict[str, str | None],
) -> Callable[..., None] | None:
    """Tuneが作業ディレクトリを変更する前にパスを解決する。"""
    paths = {}
    for team, source in sources.items():
        if team not in _TEAMS:
            raise ValueError(
                f"initial_weights: {team} は無効です。atk または def を指定してください"
            )
        if source is None:
            continue
        path = Path(source).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"initial_weights.{team}: {path}")
        if not path.is_file() or path.suffix != ".npz":
            raise ValueError(f"initial_weights.{team}: .npz ファイルを指定してください")
        paths[team] = path
    return partial(_initialize, paths) if paths else None


def _read_team(path: Path, team: str, expected: Weights) -> Weights:
    """陣営名だけを置き換え、ユニット番号と戦略番号はそのまま対応させる。"""
    with np.load(path, allow_pickle=False) as data:
        source = str(data["team"].item())
        if source not in _TEAMS:
            raise ValueError(f"{path}: 保存元の陣営が不正です")
        keys = {f"{source}{mid[3:]}/{key}" for mid in expected for key in expected[mid]}
        if set(data.files) != keys | {"team"}:
            raise ValueError(f"{path}: {team} の方策IDまたはパラメータ名が一致しません")
        result: Weights = {}
        for mid, params in expected.items():
            result[mid] = {}
            for key, ref in params.items():
                value = data[f"{source}{mid[3:]}/{key}"]
                if value.shape != ref.shape or value.dtype != ref.dtype:
                    raise ValueError(
                        f"{path}: {mid}/{key} の形状または型が一致しません"
                    )
                result[mid][key] = value
        return result


def _initialize(paths: dict[str, Path], *, algorithm: Algorithm, **kwargs: Any) -> None:
    """両陣営の検証後に一括で適用し、学習・評価用EnvRunnerにも同期する。"""
    weights: Weights = {}
    for team, path in paths.items():
        ids = [mid for mid in algorithm.config.policies if mid.startswith(team)]
        weights.update(_read_team(path, team, algorithm.get_weights(ids)))
    algorithm.set_state(
        {COMPONENT_LEARNER_GROUP: {COMPONENT_LEARNER: {COMPONENT_RL_MODULE: weights}}}
    )
