"""RLlibが長い対戦を複数のサンプルに分割するケースの検証。"""

import pytest
from ray.rllib.env.multi_agent_env_runner import MultiAgentEnvRunner

from kodoku.config_loader import load_configs
from kodoku.env import SimpleBattlefieldEnv
from kodoku.self_play.policy import FictitiousSelfPlayManager
from kodoku.self_play.sync import drain
from kodoku.training.algorithm import get_algorithm_config
from kodoku.utils import LogCallbacks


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
