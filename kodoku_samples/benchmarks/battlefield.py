"""固定した行動で描画なしの環境を測定する。時間とメモリの計測は分離する。"""

import gc
import statistics
import timeit
import tracemalloc
from collections.abc import Callable

import numpy as np

from kodoku.config_loader import load_configs
from kodoku.env import SimpleBattlefieldEnv


def microseconds(task: Callable[[], object], count: int) -> float:
    """3回の中央値を1呼び出しあたりのマイクロ秒に換算する。"""
    return statistics.median(timeit.repeat(task, number=count, repeat=3)) * 1e6 / count


def benchmark(attackers: int, defenders: int, count: int) -> None:
    """reset と描画を除き、step（観測込み）と観測単体のコストを表示する。"""
    _, config = load_configs()
    config.update(atk_num=attackers, def_num=defenders, timelimit=count * 4 + 200)
    env = SimpleBattlefieldEnv(config)
    env.reset(seed=12345)
    actions = {agent: np.zeros(2, dtype=np.float32) for agent in env.agents}

    def advance() -> None:
        _, _, terminated, truncated, _ = env.step(actions)
        if terminated["__all__"] or truncated["__all__"]:
            raise RuntimeError("計測中にエピソードが終了しました")

    for _ in range(10):
        advance()
    step = microseconds(advance, count)
    obs = microseconds(env.get_obs, count)
    gc.collect()
    tracemalloc.start()
    for _ in range(100):
        advance()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    env.close()
    print(
        f"{attackers}+{defenders}: step={step:.1f} us obs={obs:.1f} us peak={peak / 1024:.1f} KiB",
        flush=True,
    )


if __name__ == "__main__":
    for case in [(4, 3, 10000), (20, 20, 1000), (100, 100, 100)]:
        benchmark(*case)
