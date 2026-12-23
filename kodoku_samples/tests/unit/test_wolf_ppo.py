"""実際のCPU Learnerで勝敗、スケジュール、実効学習率を検証する。"""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
from ray.rllib.env.multi_agent_env_runner import MultiAgentEnvRunner
from ray.rllib.utils.metrics import NUM_ENV_STEPS_SAMPLED_LIFETIME

from kodoku.config_loader import load_configs
from kodoku.env import SimpleBattlefieldEnv
from kodoku.schemas import SelfPlayConfig
from kodoku.self_play.sync import MatchCallbacks
from kodoku.training.algorithm import get_algorithm_config
from kodoku.utils import LogCallbacks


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
