"""固定入力で試合の収集・転送・集計と戦略の一様抽選を測る。"""

import pickle
import statistics
import timeit
import tracemalloc
from collections.abc import Callable
from types import SimpleNamespace

import numpy as np

from kodoku.self_play.factory import force_for
from kodoku.self_play.outcome import finish
from kodoku.self_play.policy import FictitiousSelfPlayManager
from kodoku.self_play.sync import MatchCallbacks, MatchRouter, drain


def micros(task: Callable[[], object], count: int) -> float:
    """3回の中央値を1回のマイクロ秒に換算する。"""
    return statistics.median(timeit.repeat(task, number=count, repeat=3)) * 1e6 / count


def measure(attackers: int, defenders: int) -> None:
    """1対戦を1バッチとして固定した2陣営のサンプルを送る。"""
    manager = FictitiousSelfPlayManager(force_for, 3)
    router = MatchRouter(lambda name, _: name[:3], manager)
    config = SimpleNamespace(policy_mapping_fn=router, in_evaluation=False, policies={})
    worker = SimpleNamespace(config=config)
    group = SimpleNamespace(foreach_env_runner=lambda fn: [fn(worker)])
    algorithm = SimpleNamespace(config=config, env_runner_group=group)
    callback = MatchCallbacks()
    episode = SimpleNamespace(id_="benchmark", custom_data={}, agent_episodes={})
    for team, count in (("atk", attackers), ("def", defenders)):
        for index in range(count):
            name = f"{team}{index}"
            episode.agent_episodes[name] = SimpleNamespace(
                module_id=router(name, episode), get_return=lambda: 1.0
            )
    end = finish({"ATK_BREACH": 1}, defense_line=True, length=50)
    env = SimpleNamespace(envs=[SimpleNamespace(unwrapped=SimpleNamespace(finish=end))])

    def collect() -> None:
        callback.on_episode_end(
            episode=episode, prev_episode_chunks=[], env_runner=worker, env=env
        )

    def run() -> None:
        collect()
        callback.on_train_result(algorithm=algorithm, result={})

    collect()
    sample = drain(worker)
    size = len(pickle.dumps(sample, protocol=5))
    elapsed = micros(run, 500)
    tracemalloc.start()
    for _ in range(100):
        collect()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    drain(worker)
    print(
        f"{attackers}+{defenders}: {elapsed:.1f} us, {size} bytes, pending100={peak / 1024:.1f} KiB"
    )


if __name__ == "__main__":
    np.random.seed(12345)
    for a, d in [(4, 3), (20, 20), (100, 100)]:
        measure(a, d)
    for n in (1, 3, 10, 30):
        strategy = FictitiousSelfPlayManager(force_for, n)
        print(f"{n} strategies: {micros(strategy.policy_selection, 5000):.2f} us")
