from abc import ABCMeta, abstractmethod
from collections.abc import Callable

import numpy as np
from ray.rllib.algorithms import Algorithm
from ray.rllib.env.multi_agent_episode import MultiAgentEpisode
from ray.rllib.utils.metrics import ENV_RUNNER_RESULTS, EPISODE_MODULE_RETURN_MEAN
from ray.rllib.utils.typing import ResultDict


class PolicyMappingManager(metaclass=ABCMeta):
    @abstractmethod
    def get_policy_mapping(
        self,
        agent_id: str,
        policy_id: str,
        episode: MultiAgentEpisode,
    ) -> str:
        """Subpolicy to policy mapping function.

        Args:
            agent_id (str): Agent name
            policy_id (str): Policy name
            episode (MultiAgentEpisode): Episode instance

        Raises:
            NotImplementedError: Description

        """
        raise NotImplementedError

    @abstractmethod
    def get_policy_mapping_list(self, policy_id: str) -> list[str]:
        """Get all possible policy mapping.

        Args:
            policy_id (str): Policy name

        """
        raise NotImplementedError

    @abstractmethod
    def update_policy_configuration(
        self,
        trainer: Algorithm,
        result: ResultDict,
        reward_list: dict[str, dict],
    ) -> None:
        """Update policy mapping according to training result, if necessary.

        Args:
            trainer (Algorithm): Trainer instance
            result (ResultDict): Training result summary
            reward_list (List[Dict]): Reward list by policy

        Raises:
            NotImplementedError: Description

        """
        raise NotImplementedError


class DefaultPolicyMappingManager(PolicyMappingManager):
    """Identity policy mapping."""

    def get_policy_mapping(
        self,
        agent_id: str,
        policy_id: str,
        episode: MultiAgentEpisode,
    ) -> str:
        return policy_id

    def get_policy_mapping_list(self, policy_id: str) -> list[str]:
        return [policy_id]

    def update_policy_configuration(
        self,
        trainer: Algorithm,
        result: ResultDict,
        reward_list: dict[str, dict],
    ) -> None:
        return


class FictitiousSelfPlayManager(PolicyMappingManager):
    def __init__(
        self,
        agent_force_mapping_fn: Callable[[str], str],
        num_subpolicies: int,
        subpolicy_priority_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        wolf_fn: Callable[[float], float] | None = None,
    ):
        """FictitiousSelfPlayManager.

        This class enables plug-and-play style self-play training scheme.
        Agents are divided into two teams "blufor" and "redfor" to learn competitively,
        while each policy may have multiple "subpolicies" to represent various strategies.
        Also known as "Fictitious Self-Play", which helps faster convergence to Nash equilibrium.

        Args:
            agent_force_mapping_fn (Callable[[str], str]): Function to determine which force an agent belongs to. Must return "blufor" or "redfor".
            num_subpolicies (int): Number of subpolicies
            subpolicy_priority_fn (Optional[Callable[[np.ndarray], np.ndarray]], optional): Function to update subpolicy priority based on current payoff matrix.
            wolf_fn (Optional[Callable[[float], float]], optional): Function to scale learning rate based on "Win-or-Learn-Fast" principle.

        """
        self.agent_force_mapping_fn = agent_force_mapping_fn
        self.num_subpolicies = num_subpolicies
        self.episode_policy_mapping: dict[str, dict[str, int]] = {}
        self.episode_agent_mapping: dict[str, dict[str, str]] = {}
        self.match_results = [
            [[] for ri in range(self.num_subpolicies)]
            for bi in range(self.num_subpolicies)
        ]

        self.subpolicy_priority_fn = subpolicy_priority_fn
        self.selection = np.dstack(
            np.meshgrid(
                np.arange(self.num_subpolicies),
                np.arange(self.num_subpolicies),
            ),
        ).reshape(-1, 2)
        self.p = np.ones((self.num_subpolicies, self.num_subpolicies), dtype=np.float32)
        self.p /= np.sum(self.p)

        self.wolf_fn = wolf_fn

    def policy_selection(self) -> dict[str, int]:
        """Policy selection.

        Returns subpolicy ids for each team
        (i.e., same team agents have same subpolicy through an episode)
        Can be overriden to do something more complicated (e.g. Priorized FSP),
        as long as returning dictionary with "blufor" and "redfor" keys.

        Returns:
            Dict[str, int]: Subpolicy ids for each team

        """
        index = np.random.choice(np.arange(len(self.selection)), p=self.p.reshape(-1))
        return {
            "blufor": self.selection[index][0],
            "redfor": self.selection[index][1],
        }

    def subpolicy_name(self, policy_id: str, index: int) -> str:
        """Subpolicy naming rule (Necessary for rllib communication).

        Args:
            policy_id (str): Policy id
            index (int): Subpolicy id

        Returns:
            str: Subpolicy name

        """
        return policy_id + "_" + str(index)

    def get_policy_mapping(
        self,
        agent_id: str,
        policy_id: str,
        episode: MultiAgentEpisode,
    ) -> str:
        """Maps policy to subpolicy.

        Args:
            agent_id (str): agent id (Used to determine policy_id)
            policy_id (str): policy id
            episode (MultiAgentEpisode): episode instance

        Returns:
            str: subpolicy id

        """
        if episode is None:
            return self.subpolicy_name(policy_id, 0)
        if episode.id_ not in self.episode_policy_mapping:
            self.episode_policy_mapping[episode.id_] = self.policy_selection()
            self.episode_agent_mapping[episode.id_] = {}

        force = self.agent_force_mapping_fn(agent_id)
        assert force == "blufor" or force == "redfor", (
            'agent_force_mapping_fn must return "blufor" or "redfor".'
        )
        self.episode_agent_mapping[episode.id_][agent_id] = force
        return self.subpolicy_name(
            policy_id,
            self.episode_policy_mapping[episode.id_][force],
        )

    def get_policy_mapping_list(self, policy_id: str) -> list[str]:
        """Returns all possible subpolicy mappings from a policy.

        Args:
            policy_id (str): policy id

        Returns:
            List[str]: All possible subpolicies

        """
        return [self.subpolicy_name(policy_id, i) for i in range(self.num_subpolicies)]

    def update_policy_configuration(
        self,
        trainer: Algorithm,
        result: ResultDict,
        reward_list: dict[str, dict],
    ) -> None:
        """Update policy configuration.

        Calls user-defined configuration function after computing blufor vs redfor subpolicy reward matrix.

        Args:
            trainer (Algorithm): Trainer instance
            result (ResultDict): Training result summary
            reward_list (List[Dict]): Reward list

        """
        _, match_matrix, policy_force_mapping = self.compute_match_results(
            reward_list,
            ma_length=len(reward_list) // (self.num_subpolicies**2),
        )

        if self.subpolicy_priority_fn is not None and match_matrix is not None:
            self.p = self.subpolicy_priority_fn(match_matrix)
            self.p /= np.sum(self.p)
            assert isinstance(self.p, np.ndarray) and self.p.shape == (
                self.num_subpolicies,
                self.num_subpolicies,
            ), f"Expected a square priority matrix of size {self.num_subpolicies}"

        if self.wolf_fn is not None:
            returns = result[ENV_RUNNER_RESULTS].get(EPISODE_MODULE_RETURN_MEAN, {})
            scales = {
                mid: self.wolf_fn(returns[mid])
                for mid, forces in policy_force_mapping.items()
                if len(set(forces)) == 1
                and mid in returns
                and np.isfinite(returns[mid])
            }

            def update_rates(learner):
                for mid, scale in scales.items():
                    for _, optimizer in learner.get_optimizers_for_module(mid):
                        for group in optimizer.param_groups:
                            base = group.setdefault("initial_lr", group["lr"])
                            group["lr"] = base * scale

            for response in trainer.learner_group.foreach_learner(update_rates):
                if not response.ok:
                    raise response.get()

    def compute_match_results(
        self,
        reward_list: dict[str, dict],
        ma_length: int = 1000,
    ) -> tuple[dict[str, list[float]], np.ndarray, dict[str, list[str]]]:
        """Compute blufor vs redfor subpolicy reward matrix.

        Result of this function can be used to determine which subpolicy to utilize, which subpolicy to train more,
        or which subpolicy to choose as an opponent.
        Returns None if number of samples are insufficient (Specific subpolicy combination did not appear)

        Args:
            reward_list (List[Dict]): Reward list
            ma_length (int, optional): Maximum size how old episode to be considered for average reward computation.

        Returns:
            Tuple[Dict[str, List[float]], np.ndarray, Dict[str, List[str]]]:
                Reward list for each force
                blufor vs redfor subpolicy reward matrix
                Policy-force mapping list

        """
        # Collect performance results of each subpolicy from trajectory
        cum_reward_list_all = {"blufor": [], "redfor": []}
        policy_force_mapping = {}
        for episode_id, reward_dict in reward_list.items():
            cum_reward_list = {"blufor": [], "redfor": []}
            blufor_subpolicy_index = self.episode_policy_mapping[episode_id]["blufor"]
            redfor_subpolicy_index = self.episode_policy_mapping[episode_id]["redfor"]

            for (agent_id, subpolicy_id), reward in reward_dict.items():
                force = self.episode_agent_mapping[episode_id][agent_id]
                if force not in cum_reward_list:
                    raise ValueError(f"Unknown force: {force}")

                cum_reward_list[force].append(reward)

                if subpolicy_id not in policy_force_mapping:
                    policy_force_mapping[subpolicy_id] = []
                policy_force_mapping[subpolicy_id].append(force)

            self.match_results[blufor_subpolicy_index][redfor_subpolicy_index].append(
                np.float32(
                    [
                        np.mean(cum_reward_list["blufor"]),
                        np.mean(cum_reward_list["redfor"]),
                    ],
                ),
            )
            for force in ["blufor", "redfor"]:
                cum_reward_list_all[force].append(np.mean(cum_reward_list[force]))

        # Compute moving average
        current_match_results = np.zeros(
            (self.num_subpolicies, self.num_subpolicies, 2),
            dtype=np.float32,
        )

        for bi in range(self.num_subpolicies):
            for ri in range(self.num_subpolicies):
                if len(self.match_results[bi][ri]) == 0:
                    print(
                        "Match result computation failed due to insufficient samples.",
                    )
                    return cum_reward_list_all, None, policy_force_mapping

                if len(self.match_results[bi][ri]) <= ma_length:
                    current_match_results[bi][ri] = np.mean(
                        self.match_results[bi][ri],
                        axis=0,
                    )
                else:
                    current_match_results[bi][ri] = np.mean(
                        self.match_results[bi][ri][-ma_length:],
                        axis=0,
                    )

        return cum_reward_list_all, current_match_results, policy_force_mapping


class SelfPlayManager(FictitiousSelfPlayManager):
    """Specialized case of FictitiousSelfPlayManager where number of subpolicies is one."""

    def __init__(
        self,
        agent_force_mapping_fn: Callable[[str], str],
        wolf_fn: Callable[[float], float] | None = None,
    ):
        super().__init__(agent_force_mapping_fn, 1, wolf_fn=wolf_fn)

    def subpolicy_name(self, policy_id: str, index: int) -> str:
        return policy_id
