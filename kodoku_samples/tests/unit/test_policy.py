"""対戦履歴の集計と保持期間。"""

from types import SimpleNamespace

import numpy as np
import pytest

from kodoku.self_play.policy import FictitiousSelfPlayManager


def matchup(manager, number):
    episode = SimpleNamespace(id_=str(number))
    blue = manager.get_policy_mapping("blufor", "atk", episode)
    red = manager.get_policy_mapping("redfor", "def", episode)
    return {episode.id_: {("blufor", blue): number, ("redfor", red): -number}}


def test_history_is_bounded_and_entries_are_released():
    manager = FictitiousSelfPlayManager(str, 1, history_limit=2)
    for i in range(5):
        _, matrix, _ = manager.compute_match_results(matchup(manager, i))
    np.testing.assert_array_equal(matrix, [[[3.5, -3.5]]])
    assert len(manager.match_results[0][0]) == 2
    assert not manager.episode_policy_mapping
    assert not manager.episode_agent_mapping


def test_incomplete_matchups():
    manager = FictitiousSelfPlayManager(str, 2)
    _, matrix, _ = manager.compute_match_results(matchup(manager, 0))
    assert matrix is None


@pytest.mark.parametrize("weight", [0, -1, np.nan, np.inf])
def test_invalid_priority_preserves_distribution(weight):
    manager = FictitiousSelfPlayManager(str, 1, lambda _: np.array([[weight]]))
    with pytest.raises(ValueError):
        manager.update_policy_configuration(None, {}, matchup(manager, 0))
    np.testing.assert_array_equal(manager.p, [[1]])
