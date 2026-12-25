"""試合結果の回収、統計と同期。"""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np

from kodoku.config import StatisticsConfig
from kodoku.reward import finish
from kodoku.self_play.callbacks import MatchCallbacks, MatchRouter, collect_match
from kodoku.self_play.policy import FictitiousSelfPlayManager
from kodoku.self_play.statistics import MatchStatistics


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
    # 同じ対戦結果を追加しても確率が変わらなければ、回収だけで配信しない。
    worker.config.policy_mapping_fn.pending.append(
        collect_match(episode, [], None, str)
    )
    group = algo.env_runner_group
    group.foreach_env_runner = Mock(wraps=group.foreach_env_runner)
    callback.on_train_result(algorithm=algo, result=result)
    assert result["self_play_matches"] == 1
    group.foreach_env_runner.assert_called_once()
    callback.on_train_result(algorithm=algo, result=result)
    assert result["self_play_matches"] == 0


def test_uniform_play_counts_eliminated_agents_once():
    def part(module, value):
        return NS(module_id=module, get_return=lambda: value)

    previous = NS(
        agent_episodes={
            "b1": part("attack", 1),
            "b2": part("attack", 2),
            "r": part("defense", -1),
        }
    )
    current = NS(
        custom_data={},
        agent_episodes={"b2": part("attack", 3), "r": part("defense", -2)},
    )
    match = collect_match(
        current, [previous], None, lambda a: "redfor" if a == "r" else "blufor"
    )
    assert (match.attacker_count, match.attacker_returns["attack"]) == (2, 6)
    assert (match.defender_count, match.defender_returns["defense"]) == (1, -3)
    manager = FictitiousSelfPlayManager(str, 30)
    manager.policy_selection()
    assert not manager.update_matches(None, {}, [match])
    assert manager._history is None
    assert manager._weights is None


def test_per_module_windows():
    stats = MatchStatistics(StatisticsConfig(window_size=2, draw_score=0.25))
    assert stats.summary() == {"matches_total": 0}
    for key in ["DEF_EXTINCT", "ATK_EXTINCT", "TIMELIMIT"]:
        stats.record(
            finish({key: 1}, defense_line=False, length=8), {"a": 1}, {"b": -1}
        )
    snapshot = stats.snapshot()
    assert snapshot["a"] == dict(
        win_rate=0, score_rate=0.125, matches=3, window_matches=2, return_mean=1
    )
    assert snapshot["b"]["score_rate"] == 0.625
    assert stats.summary()["draw_rate"] == 0.5
    assert stats.summary()["timeout_rate"] == 0.5
    stats.record(
        finish({"ATK_BREACH": 1}, defense_line=True, length=2), {"d": 0}, {"e": 0}
    )
    assert stats.snapshot()["a"] == snapshot["a"]
    assert stats.summary()["matches_total"] == 4
    assert stats.summary()["episode_length_mean"] == 5
    stats.record(
        finish({"ATK_BREACH": 1}, defense_line=True, length=1),
        {"b": 1},
        {"c": 0},
    )
    assert stats.snapshot()["a"] == snapshot["a"]
    assert stats.snapshot()["c"]["matches"] == 1


def test_individual_scores_include_eliminated_units():
    def part(name, value):
        return NS(module_id=name, get_return=lambda: value)

    previous = NS(agent_episodes={"atk0": part("atk0", 1), "atk1": part("atk1", 2)})
    current = NS(
        custom_data={},
        agent_episodes={"atk1": part("atk1", 3), "def0": part("def0", -3)},
    )
    end = finish({"ATK_BREACH": 1}, defense_line=True, length=8)
    match = collect_match(
        current,
        [previous],
        end,
        lambda a: "blufor" if a.startswith("atk") else "redfor",
    )
    stats = MatchStatistics(StatisticsConfig())
    stats.update([match])
    snapshot = stats.snapshot()
    assert stats.summary()["matches_total"] == 1
    assert snapshot["atk0"]["return_mean"] == 1
    assert snapshot["atk1"]["return_mean"] == 5
    assert snapshot["def0"]["win_rate"] == 0
    assert snapshot["atk0"]["win_rate"] == snapshot["atk1"]["win_rate"] == 1
