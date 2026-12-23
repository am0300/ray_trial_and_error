"""通常学習のTensorBoardへ、Tuneと同じ階層で試合統計を書き出す。"""

from collections.abc import Iterator, Mapping
from math import isfinite
from numbers import Real
from typing import Any

SECTIONS = ("battle", "self_play", "wolf")


def match_scalars(result: Mapping[str, Any]) -> Iterator[tuple[str, float]]:
    """値のない試合や未使用の制御項目は出力しない。"""
    for section in SECTIONS:
        for key, value in result.get(section, {}).items():
            tag = f"{section}/{key}"
            if isinstance(value, Mapping):
                for name, scalar in value.items():
                    if isinstance(scalar, Real) and isfinite(scalar):
                        yield f"{tag}/{name}", float(scalar)
            elif isinstance(value, Real) and isfinite(value):
                yield tag, float(value)
