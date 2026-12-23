"""通常学習とTuneで共有するRayの寿命管理。"""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import ray


@contextmanager
def ray_session(options: dict[str, Any] | None = None) -> Iterator[None]:
    """呼び出し元が用意したRayは維持し、ここで初期化した場合だけ終了する。"""
    owns_ray = not ray.is_initialized()
    if owns_ray:
        ray.init(**(options or {}))
    try:
        yield
    finally:
        if owns_ray:
            ray.shutdown()
