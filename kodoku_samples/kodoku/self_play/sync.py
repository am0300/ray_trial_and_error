"""完了した対戦を回収して勝敗を集計し、戦略と学習率を更新する。"""

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ray.rllib.algorithms.algorithm import Algorithm
from ray.rllib.callbacks.callbacks import RLlibCallback
from ray.rllib.env.multi_agent_episode import MultiAgentEpisode

from kodoku.schemas import SelfPlayConfig
from kodoku.self_play.outcome import Finish
from kodoku.self_play.policy import FictitiousSelfPlayManager, Rewards
from kodoku.self_play.statistics import MatchStatistics

_PAIR = "kodoku_match"


@dataclass(slots=True)
class Match:
    """分割されたサンプルをつなぎ直した1対戦の記録。"""

    episode_id: str
    pair: dict[str, int]
    rewards: dict[tuple[str, str], float]
    end: Finish | None

    def record(self, stats: MatchStatistics) -> None:
        """各陣営のリターンを集計し、勝敗がある対戦を記録する。"""
        if self.end is None:
            return
        totals: defaultdict[str, float] = defaultdict(float)
        teams = {}
        for (agent, module), value in self.rewards.items():
            totals[module] += value
            teams[agent[:3]] = module
        stats.record(self.end, teams["atk"], teams["def"], totals)


class MatchRouter:
    """戦略をエピソード内に保持し、中断時にも外部の辞書に残さない。"""

    def __init__(
        self,
        mapping: Callable[[str, MultiAgentEpisode | None], str],
        manager: FictitiousSelfPlayManager | None,
        options: SelfPlayConfig | None = None,
    ) -> None:
        """各ワーカーが独立した送信待ちキューを持つ。"""
        self.mapping = mapping
        self.manager = manager
        self.options = options or SelfPlayConfig()
        self.pending: list[Match] = []

    def __call__(
        self, agent_id: str, episode: MultiAgentEpisode | None, **kwargs: Any
    ) -> str:
        """進行中の対戦は確率更新後も同じ戦略を使う。"""
        team = self.mapping(agent_id, episode)
        if self.manager is None:
            return team
        # RLlibは断片の復元中にも既存の割り当ての既定値を問い合わせる。
        # custom_dataが初期化される前に新たな抽選をしない。
        if episode is None or not hasattr(episode, "custom_data"):
            return self.manager.subpolicy_name(team, 0)
        force = self.manager.agent_force_mapping_fn(agent_id)
        if force not in ("blufor", "redfor"):
            raise ValueError(f"Unknown force: {force}")
        if _PAIR not in episode.custom_data:
            episode.custom_data[_PAIR] = self.manager.policy_selection()
        return self.manager.subpolicy_name(team, episode.custom_data[_PAIR][force])


def drain(runner: Any) -> list[Match]:
    """回収したバッチは次の学習反復へ持ち越さない。"""
    router: MatchRouter = runner.config.policy_mapping_fn
    matches, router.pending = router.pending, []
    return matches


class MatchCallbacks(RLlibCallback):
    """サンプルの断片を対戦単位で集計し、学習反復ごとに同期する。"""

    def __init__(self) -> None:
        """履歴はドライバーで最初の集計時に作る。"""
        super().__init__()
        self.stats: MatchStatistics | None = None

    def on_episode_end(
        self,
        *,
        episode: MultiAgentEpisode,
        prev_episode_chunks: list[MultiAgentEpisode],
        env_runner: Any,
        env: Any = None,
        env_index: int = 0,
        **kwargs: Any,
    ) -> None:
        """途中で撃破されたエージェントも含め、評価用の対戦は除外する。"""
        if env_runner.config.in_evaluation:
            return
        totals: defaultdict[tuple[str, str], float] = defaultdict(float)
        for chunk in [*prev_episode_chunks, episode]:
            for agent, part in chunk.agent_episodes.items():
                totals[agent, part.module_id] += float(part.get_return())
        router: MatchRouter = env_runner.config.policy_mapping_fn
        end = (
            getattr(env.envs[env_index].unwrapped, "finish", None)
            if env is not None
            else None
        )
        router.pending.append(
            Match(episode.id_, episode.custom_data.get(_PAIR, {}), dict(totals), end)
        )

    def on_train_result(
        self, *, algorithm: Algorithm, result: dict[str, Any], **kwargs: Any
    ) -> None:
        """学習側だけで履歴とWoLFを更新し、ワーカーに抽選確率を配信する。"""
        router: MatchRouter = algorithm.config.policy_mapping_fn
        manager = router.manager
        if self.stats is None:
            self.stats = MatchStatistics(router.options.statistics)
        group = algorithm.env_runner_group
        rewards: Rewards = {}
        for batch in group.foreach_env_runner(drain):
            for match in batch:
                match.record(self.stats)
                if manager is None:
                    continue
                manager.episode_policy_mapping[match.episode_id] = match.pair
                manager.episode_agent_mapping[match.episode_id] = {
                    agent: manager.agent_force_mapping_fn(agent)
                    for agent, _ in match.rewards
                }
                rewards[match.episode_id] = match.rewards
        result["battle"] = self.stats.summary()
        result["self_play"] = self.stats.snapshot()
        if manager is None:
            return
        result["self_play_matches"] = len(rewards)
        if rewards:
            manager.update_policy_configuration(algorithm, result, rewards)
        if router.options.wolf.enabled:
            from kodoku.self_play.wolf import lr_scale, update_learners

            scales = {
                mid: lr_scale(router.options.wolf, result["self_play"].get(mid, {}))
                for mid in algorithm.config.policies
            }
            result["wolf"] = update_learners(algorithm.learner_group, scales)
        if manager.subpolicy_priority_fn is None or not rewards:
            return
        weights = manager.p.copy()

        def broadcast(runner: Any) -> None:
            runner.config.policy_mapping_fn.manager.p = weights.copy()

        group.foreach_env_runner(broadcast)
