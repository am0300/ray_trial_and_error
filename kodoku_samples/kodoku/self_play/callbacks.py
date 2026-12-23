"""戦闘イベントの記録、試合の集計と戦略の同期。"""

from collections.abc import Callable, Iterable
from itertools import chain
from typing import Any

from ray.rllib.algorithms.algorithm import Algorithm
from ray.rllib.callbacks.callbacks import RLlibCallback
from ray.rllib.env.multi_agent_episode import MultiAgentEpisode
from ray.rllib.utils.metrics.metrics_logger import MetricsLogger

from kodoku.config import SelfPlayConfig
from kodoku.reward import Finish
from kodoku.self_play.policy import (
    FictitiousSelfPlayManager,
    PolicyMappingManager,
    force_for,
)
from kodoku.self_play.statistics import MatchResult, MatchStatistics

_PAIR = "kodoku_match"


def collect_match(
    episode: MultiAgentEpisode,
    previous: list[MultiAgentEpisode],
    end: Finish | None,
    team_for: Callable[[str], str],
) -> MatchResult:
    """断片をまたぐユニットを一度だけ数え、撃破前のリターンも含める。"""
    seen: set[str] = set()
    counts = {"blufor": 0, "redfor": 0}
    returns = {"blufor": 0.0, "redfor": 0.0}
    ids: dict[str, str] = {}
    for chunk in chain(previous, (episode,)):
        for agent, part in chunk.agent_episodes.items():
            team = team_for(agent)
            returns[team] += float(part.get_return())
            if agent in seen:
                continue
            seen.add(agent)
            ids[team] = part.module_id
            counts[team] += 1

    pair = episode.custom_data.get(_PAIR, {})
    return MatchResult(
        attacker_id=ids["blufor"],
        defender_id=ids["redfor"],
        attacker_return=returns["blufor"],
        defender_return=returns["redfor"],
        attacker_count=counts["blufor"],
        defender_count=counts["redfor"],
        attacker_strategy=pair.get("blufor", 0),
        defender_strategy=pair.get("redfor", 0),
        finish=end,
    )


class MatchRouter:
    """戦略をエピソード内に保持し、中断時にも外部の辞書に残さない。"""

    def __init__(
        self,
        mapping: Callable[[str, MultiAgentEpisode | None], str],
        manager: PolicyMappingManager | None,
        options: SelfPlayConfig | None = None,
    ) -> None:
        """各ワーカーが独立した送信待ちキューを持つ。"""
        self.mapping = mapping
        self._mapping_manager = manager
        self.manager = (
            manager if isinstance(manager, FictitiousSelfPlayManager) else None
        )
        self.team_for = (
            self.manager.agent_force_mapping_fn if self.manager else force_for
        )
        self.options = options or SelfPlayConfig()
        self.pending: list[MatchResult] = []

    def __call__(
        self, agent_id: str, episode: MultiAgentEpisode | None, **kwargs: Any
    ) -> str:
        """進行中の対戦は確率更新後も同じ戦略を使う。"""
        team = self.mapping(agent_id, episode)
        if self._mapping_manager is None:
            return team
        if self.manager is None:
            return self._mapping_manager.get_policy_mapping(agent_id, team, episode)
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


def drain(runner: Any) -> list[MatchResult]:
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
        router: MatchRouter = env_runner.config.policy_mapping_fn
        end = (
            getattr(env.envs[env_index].unwrapped, "finish", None)
            if env is not None
            else None
        )
        router.pending.append(
            collect_match(episode, prev_episode_chunks, end, router.team_for)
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
        matches = [
            match for batch in group.foreach_env_runner(drain) for match in batch
        ]
        self.stats.update(matches)
        result["battle"] = self.stats.summary()
        result["self_play"] = self.stats.snapshot()
        if manager is None:
            return
        result["self_play_matches"] = len(matches)
        changed = manager.update_matches(algorithm, result, matches)
        if router.options.wolf.enabled:
            from kodoku.self_play.wolf import lr_scale, update_learners

            scales = {
                mid: lr_scale(router.options.wolf, result["self_play"].get(mid, {}))
                for mid in algorithm.config.policies
            }
            result["wolf"] = update_learners(algorithm.learner_group, scales)
        if not changed:
            return
        weights = manager.p.copy()

        def broadcast(runner: Any) -> None:
            runner.config.policy_mapping_fn.manager.p = weights.copy()

        group.foreach_env_runner(broadcast)


class LogCallbacks(RLlibCallback):
    """並列環境ごとにイベントを記録する。"""

    def on_episode_step(
        self,
        *,
        episode: MultiAgentEpisode,
        env: Any,
        env_index: int,
        metrics_logger: MetricsLogger,
        **kwargs: Any,
    ) -> None:
        """現在の環境のイベントだけを反復単位で合算する。"""
        events = env.envs[env_index].unwrapped.log()["events"]
        for name, value in events.items():
            metrics_logger.log_value(("battlefield", name), float(value), reduce="sum")


def print_network_architecture(trainer: Algorithm, module_ids: Iterable[str]) -> None:
    """指定されたモジュールのネットワークを表示する。"""
    for module_id in module_ids:
        print(module_id, trainer.get_module(module_id))
