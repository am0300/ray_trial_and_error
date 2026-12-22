"""RLlib configuration shared by direct training and Tune."""

from copy import deepcopy

from ray.rllib.algorithms.algorithm_config import AlgorithmConfig
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.core.rl_module.multi_rl_module import MultiRLModuleSpec
from ray.rllib.core.rl_module.rl_module import RLModuleSpec


def get_algorithm_config(
    train_config, env_class, env_config, callbacks, policy_mapping_manager=None
) -> AlgorithmConfig:
    settings = deepcopy(train_config)
    environment = settings["environment"]
    simulation = {**env_config, **environment.pop("env_config", {})}
    sample = env_class(simulation)
    try:
        mapping = sample.get_policy_mapping_fn()
        spaces = sample.get_spaces()
    finally:
        sample.close()

    def module_for(agent_id, episode, **kwargs):
        team = mapping(agent_id, episode, **kwargs)
        if policy_mapping_manager is None:
            return team
        return policy_mapping_manager.get_policy_mapping(agent_id, team, episode)

    specs = {}
    for team, (obs, act) in spaces.items():
        ids = (
            policy_mapping_manager.get_policy_mapping_list(team)
            if policy_mapping_manager
            else [team]
        )
        for module_id in ids:
            specs[module_id] = RLModuleSpec(observation_space=obs, action_space=act)

    if settings["algorithm"] == "PPO":
        config = PPOConfig()
    else:
        from ray.tune.registry import get_trainable_cls

        config = get_trainable_cls(settings["algorithm"]).get_default_config()
    return (
        config.api_stack(
            enable_rl_module_and_learner=True, enable_env_runner_and_connector_v2=True
        )
        .framework(settings["framework"])
        .environment(env=env_class, env_config=simulation, **environment)
        .env_runners(**settings["env_runners"])
        .multi_agent(
            policies=set(specs), policy_mapping_fn=module_for, **settings["multi_agent"]
        )
        .rl_module(
            rl_module_spec=MultiRLModuleSpec(rl_module_specs=specs),
            **settings["rl_module"],
        )
        .learners(**settings["learners"])
        .training(**settings["training"])
        .evaluation(**settings["evaluation"])
        .debugging(**settings["debugging"])
        .callbacks(callbacks_class=callbacks)
    )
