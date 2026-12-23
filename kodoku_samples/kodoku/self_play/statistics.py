"""試合単位の移動統計。完了した対戦だけを学習側で集計する。"""

from collections import Counter, deque
from dataclasses import dataclass

from kodoku.schemas import StatisticsConfig
from kodoku.self_play.outcome import Finish, MatchOutcome


@dataclass(frozen=True, slots=True)
class MatchResult:
    """1試合の転送単位。対戦行列の平均と勝敗統計の合計に同じ値を使う。"""

    attacker_id: str
    defender_id: str
    attacker_return: float
    defender_return: float
    attacker_count: int
    defender_count: int
    attacker_strategy: int
    defender_strategy: int
    finish: Finish | None


class Window:
    """最古の値を差し引いて件数と合計を更新する。"""

    def __init__(self, size: int) -> None:
        """集計対象を直近size試合に制限する。"""
        self.rows: deque[dict[str, float]] = deque(maxlen=size)
        self.sums: Counter[str] = Counter()
        self.total = 0

    def add(self, **values: float) -> None:
        """1試合分の値を追加する。"""
        if len(self.rows) == self.rows.maxlen:
            self.sums.subtract(self.rows[0])
        self.rows.append(values)
        self.sums.update(values)
        self.total += 1

    def mean(self, key: str) -> float:
        """直近の平均値を返す。"""
        return self.sums[key] / len(self.rows)


class MatchStatistics:
    """試合全体とモジュール別の統計を別々に保持する。"""

    def __init__(self, config: StatisticsConfig) -> None:
        """モデルの重みや軌跡は保持しない。"""
        self.config = config
        self.battle = Window(config.window_size)
        self.modules: dict[str, Window] = {}

    def update(self, matches: list[MatchResult]) -> None:
        """完了した試合を受信順に取り込む。"""
        for match in matches:
            if match.finish is None:
                continue
            self.record(
                match.finish,
                match.attacker_id,
                match.defender_id,
                {
                    match.attacker_id: match.attacker_return,
                    match.defender_id: match.defender_return,
                },
            )

    def record(
        self, end: Finish, attack: str, defense: str, returns: dict[str, float]
    ) -> None:
        """同一モジュール同士の対戦は全体統計のみに含める。"""
        win = end.outcome == MatchOutcome.ATTACKER_WIN
        loss = end.outcome == MatchOutcome.DEFENDER_WIN
        draw = end.outcome == MatchOutcome.DRAW
        self.battle.add(
            atk_win_rate=win,
            def_win_rate=loss,
            draw_rate=draw,
            episode_length_mean=end.length,
            breach_rate=end.breach,
            timeout_rate=end.timeout,
            atk_extinct_rate=end.atk_extinct,
            def_extinct_rate=end.def_extinct,
        )
        if attack == defense:
            return
        for module, won in ((attack, win), (defense, loss)):
            if module not in self.modules:
                self.modules[module] = Window(self.config.window_size)
            self.modules[module].add(
                win_rate=won, draw_rate=draw, return_mean=returns[module]
            )

    def snapshot(self) -> dict[str, dict[str, float]]:
        """各モジュールの参加試合数、勝率、引き分け込みのスコアを返す。"""
        result = {}
        for module, window in self.modules.items():
            rate = window.mean("win_rate")
            score = (
                window.sums["win_rate"]
                + self.config.draw_score * window.sums["draw_rate"]
            ) / len(window.rows)
            result[module] = dict(
                win_rate=rate,
                score_rate=score,
                matches=window.total,
                window_matches=len(window.rows),
                return_mean=window.mean("return_mean"),
            )
        return result

    def summary(self) -> dict[str, float]:
        """未完了の期間は試合数だけを返す。"""
        return {
            "matches_total": self.battle.total,
            **{k: self.battle.mean(k) for k in self.battle.sums},
        }
