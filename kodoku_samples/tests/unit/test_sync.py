"""複数のEnvRunnerを模して集計と配信を確認する。"""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np

from kodoku.self_play.policy import FictitiousSelfPlayManager
from kodoku.self_play.sync import MatchCallbacks, MatchRouter


def make_router():
    manager = FictitiousSelfPlayManager(
        str, 2, lambda matrix: np.array([[0, 1], [0, 0]])
    )
    return MatchRouter(lambda agent, episode: agent, manager)


def test_collect_chunks_and_broadcast():
    workers = [
        NS(config=NS(policy_mapping_fn=make_router(), in_evaluation=False))
        for _ in range(2)
    ]
    driver = make_router()
    algo = NS(
        config=NS(policy_mapping_fn=driver),
        env_runner_group=NS(foreach_env_runner=lambda f: [f(w) for w in workers]),
    )
    callback = MatchCallbacks()
    for index in range(4):
        worker = workers[index % 2]
        router = worker.config.policy_mapping_fn
        router.manager.p = np.eye(4)[index].reshape(2, 2)
        episode = NS(id_=str(index), custom_data={}, agent_episodes={})
        for agent in ("blufor", "redfor"):
            episode.agent_episodes[agent] = NS(
                module_id=router(agent, episode), get_return=Mock(return_value=1.0)
            )
        callback.on_episode_end(
            episode=episode,
            prev_episode_chunks=[NS(agent_episodes=episode.agent_episodes)],
            env_runner=worker,
        )
    result = {}
    callback.on_train_result(algorithm=algo, result=result)
    assert result["self_play_matches"] == 4
    for row in driver.manager.match_results:
        for history in row:
            np.testing.assert_array_equal(history[0], [2.0, 2.0])
    for worker in workers:
        router = worker.config.policy_mapping_fn
        new = NS(custom_data={})
        assert router("blufor", new) == "blufor_0"
        assert router("redfor", new) == "redfor_1"
        assert router("blufor", episode) == "blufor_1"
    callback.on_train_result(algorithm=algo, result=result)
    assert result["self_play_matches"] == 0
