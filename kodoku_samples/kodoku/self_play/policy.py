"""エージェントの戦略割り当てと自己対戦の集計。"""

from abc import ABCMeta, abstractmethod
from collections import deque
from collections.abc import Callable
from typing import Any

import numpy as np
from ray.rllib.algorithms import Algorithm
from ray.rllib.env.multi_agent_episode import MultiAgentEpisode
from ray.rllib.utils.metrics import ENV_RUNNER_RESULTS, EPISODE_MODULE_RETURN_MEAN
from ray.rllib.utils.typing import ResultDict

type Rewards = dict[str, dict[tuple[str, str], float]]


class PolicyMappingManager(metaclass=ABCMeta):
    """学習モジュールへの割り当て規則。"""

    @abstractmethod
    def get_policy_mapping(
        self,
        agent_id: str,
        policy_id: str,
        episode: MultiAgentEpisode | None,
    ) -> str:
        """エピソード中のエージェントに対応するモジュールIDを返す。"""
        raise NotImplementedError

    @abstractmethod
    def get_policy_mapping_list(self, policy_id: str) -> list[str]:
        """候補のモジュールIDを列挙する。"""
        raise NotImplementedError

    @abstractmethod
    def update_policy_configuration(
        self,
        trainer: Algorithm,
        result: ResultDict,
        reward_list: Rewards,
    ) -> None:
        """学習結果を次の対戦に反映する。"""
        raise NotImplementedError


class DefaultPolicyMappingManager(PolicyMappingManager):
    """元のIDをそのまま使う。"""

    def get_policy_mapping(
        self,
        agent_id: str,
        policy_id: str,
        episode: MultiAgentEpisode | None,
    ) -> str:
        """指定されたIDを維持する。"""
        return policy_id

    def get_policy_mapping_list(self, policy_id: str) -> list[str]:
        """候補は指定されたIDのみ。"""
        return [policy_id]

    def update_policy_configuration(
        self,
        trainer: Algorithm,
        result: ResultDict,
        reward_list: Rewards,
    ) -> None:
        """固定割り当てのため更新は不要。"""
        return


class FictitiousSelfPlayManager(PolicyMappingManager):
    """複数の戦略から対戦する組を選ぶ自己対戦。"""

    def __init__(
        self,
        agent_force_mapping_fn: Callable[[str], str],
        num_subpolicies: int,
        subpolicy_priority_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        wolf_fn: Callable[[float], float] | None = None,
        *,
        history_limit: int = 1000,
    ) -> None:
        """対戦履歴の保持件数は戦略の組ごとに指定する。"""
        if num_subpolicies < 1 or history_limit < 1:
            raise ValueError("戦略数と履歴件数には正の整数を指定してください")
        self.agent_force_mapping_fn = agent_force_mapping_fn
        self.num_subpolicies = num_subpolicies
        self.episode_policy_mapping: dict[str, dict[str, int]] = {}
        self.episode_agent_mapping: dict[str, dict[str, str]] = {}
        self.match_results: list[list[deque[np.ndarray]]] = [
            [deque(maxlen=history_limit) for ri in range(self.num_subpolicies)]
            for bi in range(self.num_subpolicies)
        ]

        self.subpolicy_priority_fn = subpolicy_priority_fn
        # 報酬行列と同じく行が青、列が赤。flatten後の抽選順と一致させる。
        self.selection = np.indices((num_subpolicies, num_subpolicies)).reshape(2, -1).T
        self.p = np.ones((self.num_subpolicies, self.num_subpolicies), dtype=np.float32)
        self.p /= np.sum(self.p)

        self.wolf_fn = wolf_fn

    def policy_selection(self) -> dict[str, int]:
        """同じ陣営の全員が使う戦略を抽選する。"""
        index = np.random.choice(len(self.selection), p=self.p.reshape(-1))
        return {
            "blufor": int(self.selection[index, 0]),
            "redfor": int(self.selection[index, 1]),
        }

    def subpolicy_name(self, policy_id: str, index: int) -> str:
        """戦略番号を付けてモジュールIDを作る。"""
        return policy_id + "_" + str(index)

    def get_policy_mapping(
        self,
        agent_id: str,
        policy_id: str,
        episode: MultiAgentEpisode | None,
    ) -> str:
        """初回に抽選し、同じエピソード中は戦略を固定する。"""
        if episode is None:
            return self.subpolicy_name(policy_id, 0)
        if episode.id_ not in self.episode_policy_mapping:
            self.episode_policy_mapping[episode.id_] = self.policy_selection()
            self.episode_agent_mapping[episode.id_] = {}

        force = self.agent_force_mapping_fn(agent_id)
        if force not in ("blufor", "redfor"):
            raise ValueError(f"Unknown force: {force}")
        self.episode_agent_mapping[episode.id_][agent_id] = force
        return self.subpolicy_name(
            policy_id,
            self.episode_policy_mapping[episode.id_][force],
        )

    def get_policy_mapping_list(self, policy_id: str) -> list[str]:
        """候補を戦略番号順に返す。"""
        return [self.subpolicy_name(policy_id, i) for i in range(self.num_subpolicies)]

    def update_policy_configuration(
        self,
        trainer: Algorithm,
        result: ResultDict,
        reward_list: Rewards,
    ) -> None:
        """対戦結果から抽選確率とWoLFの学習率を更新する。"""
        _, match_matrix, policy_force_mapping = self.compute_match_results(
            reward_list,
            ma_length=len(reward_list) // (self.num_subpolicies**2),
        )

        if self.subpolicy_priority_fn is not None and match_matrix is not None:
            weights = np.asarray(self.subpolicy_priority_fn(match_matrix), dtype=float)
            total = weights.sum()
            if (
                weights.shape != self.p.shape
                or not np.isfinite(total)
                or total <= 0
                or np.any(weights < 0)
            ):
                raise ValueError(
                    "戦略の重みには合計が正の有限な非負の正方行列を指定してください"
                )
            self.p = weights / total

        if self.wolf_fn is not None:
            returns = result[ENV_RUNNER_RESULTS].get(EPISODE_MODULE_RETURN_MEAN, {})
            scales = {
                module_id: self.wolf_fn(returns[module_id])
                for module_id, forces in policy_force_mapping.items()
                if len(set(forces)) == 1
                and module_id in returns
                and np.isfinite(returns[module_id])
            }

            def update_rates(learner: Any) -> None:
                for module_id, scale in scales.items():
                    for _, optimizer in learner.get_optimizers_for_module(module_id):
                        for group in optimizer.param_groups:
                            base = group.setdefault("initial_lr", group["lr"])
                            group["lr"] = base * scale

            for response in trainer.learner_group.foreach_learner(update_rates):
                if not response.ok:
                    raise response.get()

    def discard_episode(self, episode_id: str) -> None:
        """集計済み、または途中で中断した対戦の割り当てを破棄する。"""
        self.episode_agent_mapping.pop(episode_id, None)
        self.episode_policy_mapping.pop(episode_id, None)

    def compute_match_results(
        self, reward_list: Rewards, ma_length: int = 1000
    ) -> tuple[dict[str, list[float]], np.ndarray | None, dict[str, list[str]]]:
        """完了した対戦を一度だけ集計する。未対戦の組が残る間は行列を返さない。

        ma_length が0の場合は保持中の全履歴を使う。行が青、列が赤の戦略番号。
        """
        if ma_length < 0:
            raise ValueError("ma_length must be non-negative")
        totals: dict[str, list[float]] = {"blufor": [], "redfor": []}
        forces: dict[str, list[str]] = {}
        for episode_id, rewards in reward_list.items():
            pair = self.episode_policy_mapping[episode_id]
            agents = self.episode_agent_mapping[episode_id]
            scores: dict[str, list[float]] = {"blufor": [], "redfor": []}
            for (agent_id, module_id), reward in rewards.items():
                force = agents[agent_id]
                scores[force].append(reward)
                forces.setdefault(module_id, []).append(force)
            means = [float(np.mean(scores[force])) for force in ("blufor", "redfor")]
            totals["blufor"].append(means[0])
            totals["redfor"].append(means[1])
            self.match_results[pair["blufor"]][pair["redfor"]].append(
                np.asarray(means, dtype=np.float32)
            )
            self.discard_episode(episode_id)

        matrix = np.empty(
            (self.num_subpolicies, self.num_subpolicies, 2), dtype=np.float32
        )
        for blue, row in enumerate(self.match_results):
            for red, history in enumerate(row):
                if not history:
                    return totals, None, forces
                matrix[blue, red] = np.mean(list(history)[-ma_length:], axis=0)
        return totals, matrix, forces


class SelfPlayManager(FictitiousSelfPlayManager):
    """戦略が1種類の自己対戦。"""

    def __init__(
        self,
        agent_force_mapping_fn: Callable[[str], str],
        wolf_fn: Callable[[float], float] | None = None,
        *,
        history_limit: int = 1000,
    ) -> None:
        """各陣営に固定の戦略を割り当てる。"""
        super().__init__(
            agent_force_mapping_fn, 1, wolf_fn=wolf_fn, history_limit=history_limit
        )

    def subpolicy_name(self, policy_id: str, index: int) -> str:
        """単一戦略なので番号を付けない。"""
        return policy_id
