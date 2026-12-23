"""完了した対戦を各EnvRunnerから回収し、次の抽選確率だけを配信する。"""

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ray.rllib.algorithms.algorithm import Algorithm
from ray.rllib.callbacks.callbacks import RLlibCallback
from ray.rllib.env.multi_agent_episode import MultiAgentEpisode

from kodoku.self_play.policy import FictitiousSelfPlayManager, Rewards

_PAIR = "kodoku_match"


@dataclass(slots=True)
class Match:
    """分割されたサンプルをつなぎ直した1対戦の記録。"""

    episode_id: str
    pair: dict[str, int]
    rewards: dict[tuple[str, str], float]


class MatchRouter:
    """戦略をエピソード内に保持し、中断時にも外部の辞書に残さない。"""

    def __init__(
        self,
        mapping: Callable[[str, MultiAgentEpisode | None], str],
        manager: FictitiousSelfPlayManager,
    ) -> None:
        """各ワーカーが独立した送信待ちキューを持つ。"""
        self.mapping = mapping
        self.manager = manager
        self.pending: list[Match] = []

    def __call__(
        self, agent_id: str, episode: MultiAgentEpisode | None, **kwargs: Any
    ) -> str:
        """進行中の対戦は確率更新後も同じ戦略を使う。"""
        team = self.mapping(agent_id, episode)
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

    def on_episode_end(
        self,
        *,
        episode: MultiAgentEpisode,
        prev_episode_chunks: list[MultiAgentEpisode],
        env_runner: Any,
        **kwargs: Any,
    ) -> None:
        """途中で撃破されたエージェントも含め、評価用の対戦は除外する。"""
        if env_runner.config.in_evaluation or _PAIR not in episode.custom_data:
            return
        totals: defaultdict[tuple[str, str], float] = defaultdict(float)
        for chunk in [*prev_episode_chunks, episode]:
            for agent, part in chunk.agent_episodes.items():
                totals[agent, part.module_id] += float(part.get_return())
        router: MatchRouter = env_runner.config.policy_mapping_fn
        router.pending.append(
            Match(episode.id_, episode.custom_data[_PAIR], dict(totals))
        )

    def on_train_result(
        self, *, algorithm: Algorithm, result: dict[str, Any], **kwargs: Any
    ) -> None:
        """学習側だけで履歴とWoLFを更新し、ワーカーに抽選確率を配信する。"""
        manager: FictitiousSelfPlayManager = algorithm.config.policy_mapping_fn.manager
        group = algorithm.env_runner_group
        rewards: Rewards = {}
        for batch in group.foreach_env_runner(drain):
            for match in batch:
                manager.episode_policy_mapping[match.episode_id] = match.pair
                manager.episode_agent_mapping[match.episode_id] = {
                    agent: manager.agent_force_mapping_fn(agent)
                    for agent, _ in match.rewards
                }
                rewards[match.episode_id] = match.rewards
        result["self_play_matches"] = len(rewards)
        if rewards:
            manager.update_policy_configuration(algorithm, result, rewards)
        weights = manager.p.copy()

        def broadcast(runner: Any) -> None:
            runner.config.policy_mapping_fn.manager.p = weights.copy()

        group.foreach_env_runner(broadcast)
