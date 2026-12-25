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
@pytest.mark.parametrize("sharing", ["team", "individual"])
def test_ppo_updates_each_module(mode, sharing):
    train, simulation = load_configs()
    train["environment"]["env_config"]["render"] = False
    simulation.update(timelimit=8, battle_mode=mode, policy_sharing=sharing)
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
        modules = (
            SimpleBattlefieldEnv(simulation).possible_agents
            if sharing == "individual"
            else ("atk", "def")
        )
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
    ("mode", "sharing"), [("asymmetric", "team"), ("symmetric", "individual")]
)
def test_match_spans_multiple_rollouts(mode, sharing):
    train, simulation = load_configs()
    train["environment"]["env_config"]["render"] = False
    train["env_runners"]["num_envs_per_env_runner"] = 1
    simulation.update(
        battle_mode=mode,
        policy_sharing=sharing,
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
        for team, scores, strategy in (
            ("atk", match.attacker_returns, match.attacker_strategy),
            ("def", match.defender_returns, match.defender_strategy),
        ):
            names = (
                [team]
                if sharing == "team"
                else [f"{team}{i}" for i in range(simulation[f"{team}_num"])]
            )
            assert set(scores) == {f"{name}_{strategy}" for name in names}
        assert match.attacker_count == simulation["atk_num"]
        assert match.defender_count == simulation["def_num"]
        expected = 0.0 if mode == "symmetric" else 0.5
        assert sum(match.attacker_returns.values()) == pytest.approx(
            -expected * match.attacker_count
        )
        assert sum(match.defender_returns.values()) == pytest.approx(
            expected * match.defender_count
        )
        assert not drain(runner)
    finally:
        runner.stop()


@pytest.mark.parametrize("sharing", ["team", "individual"])
def test_schedule_after_two_updates(sharing):
    train, sim = load_configs()
    train["environment"]["env_config"]["render"] = False
    train["training"].update(lr=[[0, 0.0004], [64, 0.0002]], num_epochs=1)
    sim.update(
        timelimit=8,
        atk_unit_speed=0,
        def_unit_speed=0,
        policy_sharing=sharing,
        battle_mode="asymmetric",
    )
    options = SelfPlayConfig(
        mode="self_play",
        wolf={"enabled": True, "min_episodes": 1, "losing_lr_scale": 1.5},
    )
    config = get_algorithm_config(
        train, SimpleBattlefieldEnv, sim, LogCallbacks, self_play_config=options
    )
    with ExitStack() as stack:
        runner = MultiAgentEnvRunner(config=config)
        stack.callback(runner.stop)
        learner = config.build_learner(spaces=runner.get_spaces())
        stack.callback(learner.shutdown)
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
            assert set(result["self_play"]) == set(config.policies)
            for module in config.policies:
                assert result["self_play"][module]["matches"] == step // 8
                scale = 1.5 if module.startswith("atk") else 0.25
                opt = learner.get_optimizers_for_module(module)[0][1]
                assert opt.param_groups[0]["lr"] == pytest.approx(base * scale)


@pytest.mark.parametrize("sharing", ["team", "individual"])
def test_warm_start_and_frozen_opponent(tmp_path, monkeypatch, sharing):
    """同じ保存先から別名の2方策を初期化し、攻撃側だけ更新する。"""
    import numpy as np
    import ray

    # Rayサービスとオブジェクトストアだけを置き換え、PPOの初期化と同期を通す。
    monkeypatch.setattr(ray, "init", Mock())
    monkeypatch.setattr(ray, "put", lambda value, **kwargs: value)
    monkeypatch.setattr(ray, "get", lambda value, **kwargs: value)
    train, sim = load_configs()
    train["environment"]["env_config"]["render"] = False
    train["training"]["num_epochs"] = 1
    sim.update(timelimit=8, atk_unit_speed=0, def_unit_speed=0)
    source_config = get_algorithm_config(train, SimpleBattlefieldEnv, sim, LogCallbacks)
    with ExitStack() as stack:
        runner = MultiAgentEnvRunner(config=source_config)
        stack.callback(runner.stop)
        learner = source_config.build_learner(spaces=runner.get_spaces())
        stack.callback(learner.shutdown)
        source = learner.module["atk"]
        with torch.no_grad():
            for param in source.parameters():
                param.fill_(0.007)
        expected = source.get_state()
        path = source.save_to_path(str(tmp_path / "source"))

    atk, defense = ("atk", "def") if sharing == "team" else ("atk0", "def0")
    sim["policy_sharing"] = sharing
    train["initial_weights"] = {atk: path, defense: path}
    train["multi_agent"]["policies_to_train"] = [atk]
    config = get_algorithm_config(train, SimpleBattlefieldEnv, sim, LogCallbacks)
    algo = config.build_algo()
    try:
        before = algo.get_weights()
        for mid in (atk, defense):
            assert before[mid].keys() == expected.keys()
            for key, value in before[mid].items():
                np.testing.assert_array_equal(value, expected[key])
            for key, value in (
                algo.get_module(mid).get_state(inference_only=True).items()
            ):
                np.testing.assert_array_equal(value, expected[key])
        algo.train()
        after = algo.get_weights()
        assert any(not np.array_equal(v, expected[k]) for k, v in after[atk].items())
        for key, value in after[defense].items():
            np.testing.assert_array_equal(value, expected[key])
    finally:
        algo.stop()
