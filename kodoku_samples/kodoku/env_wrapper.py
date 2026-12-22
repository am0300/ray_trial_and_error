"""Multi-agent environment interface."""

from abc import ABC, abstractmethod
from collections.abc import Callable

from ray.rllib.env.multi_agent_env import MultiAgentEnv
from ray.rllib.env.multi_agent_episode import MultiAgentEpisode


class MultiEnvWrapper(MultiAgentEnv, ABC):
    @abstractmethod
    def get_policy_mapping_fn(self) -> Callable[[str, MultiAgentEpisode], str]:
        """Return a serializable agent-to-module mapping."""

    @abstractmethod
    def get_spaces(self):
        """Return observation and action spaces keyed by team."""

    @abstractmethod
    def log(self) -> dict:
        """Return the most recent simulator events."""
