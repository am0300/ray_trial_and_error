"""自己対戦の戦略選択とマネージャーの生成。"""

from abc import ABCMeta, abstractmethod
from collections import deque
from collections.abc import Callable
from itertools import islice

import numpy as np
from ray.rllib.algorithms import Algorithm
from ray.rllib.env.multi_agent_episode import MultiAgentEpisode
from ray.rllib.utils.metrics import ENV_RUNNER_RESULTS, EPISODE_MODULE_RETURN_MEAN
from ray.rllib.utils.typing import ResultDict

from kodoku.config import SelfPlayConfig
from kodoku.self_play.statistics import MatchResult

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
        self._history_limit = history_limit
        self._history: list[list[deque[np.ndarray]]] | None = None
        self.subpolicy_priority_fn = subpolicy_priority_fn
        self._weights: np.ndarray | None = None
        self.wolf_fn = wolf_fn

    @property
    def match_results(self) -> list[list[deque[np.ndarray]]]:
        """優先度計算または明示的な履歴参照時だけ対戦表を確保する。"""
        if self._history is None:
            indices = range(self.num_subpolicies)
            self._history = [
                [deque(maxlen=self._history_limit) for _ in indices] for _ in indices
            ]
        return self._history

    @property
    def p(self) -> np.ndarray:
        """互換用の抽選確率行列。通常の一様抽選では作らない。"""
        if self._weights is None:
            n = self.num_subpolicies
            self._weights = np.full((n, n), 1 / (n * n), dtype=np.float32)
        return self._weights

    @p.setter
    def p(self, weights: np.ndarray) -> None:
        self._weights = weights

    def policy_selection(self) -> dict[str, int]:
        """行が青、列が赤。従来と同じく1試合につき一様乱数を1回消費する。"""
        count = self.num_subpolicies**2
        if self._weights is None:
            index = int(np.random.random() * count)
        else:
            index = int(np.random.choice(count, p=self._weights.ravel()))
        blue, red = divmod(index, self.num_subpolicies)
        return {"blufor": blue, "redfor": red}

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

        self._update_weights(match_matrix)
        self._apply_wolf(trainer, result, policy_force_mapping)

    def update_matches(
        self, trainer: Algorithm, result: ResultDict, matches: list[MatchResult]
    ) -> bool:
        """集計済みの試合を受け取り、抽選確率を変更した場合だけ配信を要求する。"""
        if not matches:
            return False
        if self.wolf_fn is not None:
            teams: dict[str, list[str]] = {}
            for match in matches:
                teams.setdefault(match.attacker_id, []).append("blufor")
                teams.setdefault(match.defender_id, []).append("redfor")
            self._apply_wolf(trainer, result, teams)
        if self.subpolicy_priority_fn is None and self._history is None:
            return False
        self._record_matches(matches)
        if self.subpolicy_priority_fn is None:
            return False
        return self._update_weights(
            self._matrix(len(matches) // self.num_subpolicies**2)
        )

    def _record_matches(self, matches: list[MatchResult]) -> None:
        """戦略の評価には人数の異なる陣営を比較できるよう、1体あたりの値を使う。"""
        table = self.match_results
        for match in matches:
            means = np.array(
                [
                    match.attacker_return / match.attacker_count,
                    match.defender_return / match.defender_count,
                ],
                dtype=np.float32,
            )
            table[match.attacker_strategy][match.defender_strategy].append(means)

    def _update_weights(self, matrix: np.ndarray | None) -> bool:
        if self.subpolicy_priority_fn is None or matrix is None:
            return False
        weights = np.asarray(self.subpolicy_priority_fn(matrix), dtype=float)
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
        normalized = weights / total
        if np.array_equal(normalized, self.p):
            return False
        self.p = normalized
        return True

    def _apply_wolf(
        self, trainer: Algorithm, result: ResultDict, teams: dict[str, list[str]]
    ) -> None:
        if self.wolf_fn is None:
            return
        from kodoku.self_play.wolf import update_learners

        returns = result[ENV_RUNNER_RESULTS].get(EPISODE_MODULE_RETURN_MEAN, {})
        scales = {
            module_id: self.wolf_fn(returns[module_id])
            for module_id, forces in teams.items()
            if len(set(forces)) == 1
            and module_id in returns
            and np.isfinite(returns[module_id])
        }
        result["wolf"] = update_learners(trainer.learner_group, scales)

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

        return totals, self._matrix(ma_length), forces

    def _matrix(self, length: int) -> np.ndarray | None:
        """可変長の末尾だけ参照し、0なら全履歴を使う。"""
        matrix = np.empty(
            (self.num_subpolicies, self.num_subpolicies, 2), dtype=np.float32
        )
        for blue, row in enumerate(self.match_results):
            for red, history in enumerate(row):
                if not history:
                    return None
                recent = list(islice(reversed(history), length or None))
                recent.reverse()
                matrix[blue, red] = np.mean(recent, axis=0)
        return matrix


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


def force_for(agent_id: str) -> str:
    """攻撃側を青、防御側を赤として対戦行列に対応付ける。"""
    if agent_id.startswith("atk"):
        return "blufor"
    if agent_id.startswith("def"):
        return "redfor"
    raise ValueError(f"Unknown agent: {agent_id}")


def create_manager(
    settings: SelfPlayConfig, *, shared: bool
) -> FictitiousSelfPlayManager | None:
    """同一方策しか使えない構成では勝敗による学習率制御を禁止する。"""
    if settings.mode == "disabled":
        return None
    if settings.wolf.enabled and shared and settings.num_subpolicies == 1:
        raise ValueError("WoLFで方策を共有するには2戦略以上が必要です")
    if settings.mode == "self_play":
        return SelfPlayManager(force_for, history_limit=settings.history_limit)
    return FictitiousSelfPlayManager(
        force_for, settings.num_subpolicies, history_limit=settings.history_limit
    )
