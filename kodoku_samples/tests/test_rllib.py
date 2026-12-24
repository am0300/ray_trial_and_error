"""CPU上で実際のEnvRunnerとLearnerを組み合わせて検証する。"""

from contextlib import ExitStack
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch
from ray.rllib.env.multi_agent_env_runner import MultiAgentEnvRunner
from ray.rllib.utils.metrics import NUM_ENV_STEPS_SAMPLED_LIFETIME

from kodoku.algorithm import get_algorithm_config
from kodoku.config import SelfPlayConfig, load_configs
from kodoku.env import SimpleBattlefieldEnv
from kodoku.self_play.callbacks import LogCallbacks, MatchCallbacks, drain
from kodoku.self_play.policy import FictitiousSelfPlayManager


@pytest.mark.parametrize("mode", ["asymmetric", "symmetric"])
@pytest.mark.parametrize("shared", [False, True])
def test_ppo_updates_each_module(mode, shared):
    train, simulation = load_configs()
    train["environment"]["env_config"]["render"] = False
    simulation.update(timelimit=8, battle_mode=mode, share_policy=shared)
    config = get_algorithm_config(train, SimpleBattlefieldEnv, simulation, LogCallbacks)
    assert config.enable_rl_module_and_learner
    assert config.enable_env_runner_and_connector_v2
    config.validate()
    with ExitStack() as stack:
        runner = MultiAgentEnvRunner(config=config)
        stack.callback(runner.stop)
        episodes = runner.sample(num_timesteps=32)
        learner = config.build_learner(spaces=runner.get_spaces())
        stack.callback(learner.shutdown)
        modules = ("common",) if shared else ("atk", "def")
        assert set(config.policies) == set(modules)
        before = {
            m: [p.detach().clone() for p in learner.module[m].parameters()]
            for m in modules
        }
        learner.update(episodes=episodes)
        for m in modules:
            params = list(learner.module[m].parameters())
            assert all(torch.isfinite(p).all() for p in params)
            assert any(
                not torch.equal(old, p)
                for old, p in zip(before[m], params, strict=True)
            )


@pytest.mark.parametrize(
    ("mode", "shared"), [("asymmetric", False), ("symmetric", True)]
)
def test_match_spans_multiple_rollouts(mode, shared):
    train, simulation = load_configs()
    train["environment"]["env_config"]["render"] = False
    train["env_runners"]["num_envs_per_env_runner"] = 1
    simulation.update(
        battle_mode=mode,
        share_policy=shared,
        timelimit=8,
        atk_unit_speed=0,
        def_unit_speed=0,
    )
    manager = FictitiousSelfPlayManager(
        lambda name: "blufor" if name.startswith("atk") else "redfor", 2
    )
    config = get_algorithm_config(
        train, SimpleBattlefieldEnv, simulation, LogCallbacks, manager
    )
    runner = MultiAgentEnvRunner(config=config)
    try:
        runner.sample(num_timesteps=4)
        assert not drain(runner)
        runner.sample(num_timesteps=4)
        (match,) = drain(runner)
        attack, defense = ("common", "common") if shared else ("atk", "def")
        assert match.attacker_id == f"{attack}_{match.attacker_strategy}"
        assert match.defender_id == f"{defense}_{match.defender_strategy}"
        assert match.attacker_count == simulation["atk_num"]
        assert match.defender_count == simulation["def_num"]
        expected = 0.0 if mode == "symmetric" else 0.5
        assert match.attacker_return == pytest.approx(-expected * match.attacker_count)
        assert match.defender_return == pytest.approx(expected * match.defender_count)
        assert not drain(runner)
    finally:
        runner.stop()


def test_schedule_after_two_updates():
    train, sim = load_configs()
    train["environment"]["env_config"]["render"] = False
    train["training"].update(lr=[[0, 0.0004], [64, 0.0002]], num_epochs=1)
    sim.update(
        timelimit=8,
        atk_unit_speed=0,
        def_unit_speed=0,
        share_policy=False,
        battle_mode="asymmetric",
    )
    options = SelfPlayConfig(
        mode="self_play",
        wolf={"enabled": True, "min_episodes": 1, "losing_lr_scale": 1.5},
    )
    config = get_algorithm_config(
        train, SimpleBattlefieldEnv, sim, LogCallbacks, self_play_config=options
    )
    runner = MultiAgentEnvRunner(config=config)
    try:
        learner = config.build_learner(spaces=runner.get_spaces())
        try:
            algo = NS(
                config=config,
                env_runner_group=NS(foreach_env_runner=lambda fn: [fn(runner)]),
                learner_group=NS(
                    foreach_learner=lambda fn: [
                        NS(ok=True, get=Mock(return_value=fn(learner)))
                    ]
                ),
            )
            callback = MatchCallbacks()
            for step, base in [(32, 0.0003), (64, 0.0002)]:
                episodes = runner.sample(num_timesteps=32)
                learner.update(
                    episodes=episodes, timesteps={NUM_ENV_STEPS_SAMPLED_LIFETIME: step}
                )
                result = {}
                callback.on_train_result(algorithm=algo, result=result)
                assert result["battle"]["matches_total"] == step // 8
                assert result["battle"]["def_win_rate"] == 1
                for module, scale in [("atk", 1.5), ("def", 0.25)]:
                    opt = learner.get_optimizers_for_module(module)[0][1]
                    assert opt.param_groups[0]["lr"] == pytest.approx(base * scale)
        finally:
            learner.shutdown()
    finally:
        runner.stop()
