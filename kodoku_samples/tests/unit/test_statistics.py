"""対戦履歴の上限、引き分け、戦略ごとの分母を確認する。"""

from kodoku.schemas import StatisticsConfig
from kodoku.self_play.outcome import finish
from kodoku.self_play.statistics import MatchStatistics


def test_per_module_windows():
    stats = MatchStatistics(StatisticsConfig(window_size=2, draw_score=0.25))
    assert stats.summary() == {"matches_total": 0}
    for key in ["DEF_EXTINCT", "ATK_EXTINCT", "TIMELIMIT"]:
        stats.record(
            finish({key: 1}, defense_line=False, length=8), "a", "b", {"a": 1, "b": -1}
        )
    snapshot = stats.snapshot()
    assert snapshot["a"] == dict(
        win_rate=0, score_rate=0.125, matches=3, window_matches=2, return_mean=1
    )
    assert snapshot["b"]["score_rate"] == 0.625
    assert stats.summary()["draw_rate"] == 0.5
    assert stats.summary()["timeout_rate"] == 0.5
    stats.record(
        finish({"ATK_BREACH": 1}, defense_line=True, length=2), "c", "c", {"c": 0}
    )
    assert stats.snapshot() == snapshot
    assert stats.summary()["matches_total"] == 4
    assert stats.summary()["episode_length_mean"] == 5
    stats.record(
        finish({"ATK_BREACH": 1}, defense_line=True, length=1),
        "b",
        "c",
        {"b": 1, "c": 0},
    )
    assert stats.snapshot()["a"] == snapshot["a"]
    assert stats.snapshot()["c"]["matches"] == 1
