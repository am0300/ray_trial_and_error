"""Episode metrics for the battlefield environment."""

from ray.rllib.callbacks.callbacks import RLlibCallback
from ray.rllib.env.multi_agent_episode import MultiAgentEpisode


class LogCallbacks(RLlibCallback):
    def on_episode_step(
        self, *, episode: MultiAgentEpisode, env, env_index, metrics_logger, **kwargs
    ):
        events = env.envs[env_index].unwrapped.log()["events"]
        for name, value in events.items():
            metrics_logger.log_value(("battlefield", name), float(value), reduce="sum")


def print_network_architecture(trainer, module_ids):
    for module_id in module_ids:
        print(module_id, trainer.get_module(module_id))
