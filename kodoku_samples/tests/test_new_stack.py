"""CPU smoke tests that do not need a running Ray cluster."""

import unittest

import numpy as np
import torch
from ray.rllib.env.multi_agent_env_runner import MultiAgentEnvRunner

from kodoku.config import load_configs
from kodoku.env import SimpleBattlefieldEnv
from kodoku.self_play.callbacks import LogCallbacks
from kodoku.training.algorithm import get_algorithm_config


def advance(env):
    return env.step({name: np.zeros(2, dtype=np.float32) for name in env.agents})


class EnvironmentTest(unittest.TestCase):
    def test_eliminated_agent_is_reported_once(self):
        env = SimpleBattlefieldEnv({})
        env.reset(seed=2)
        env.sim.atk_units[0].hp = 0
        obs, rewards, terminated, _, _ = advance(env)
        self.assertTrue(terminated["atk0"])
        self.assertFalse(terminated["__all__"])
        self.assertIn("atk0", rewards)
        self.assertNotIn("atk0", obs)
        for field in advance(env):
            self.assertNotIn("atk0", field)
        self.assertIn("atk0", env.reset()[0])

    def test_time_limit_returns_final_observations(self):
        env = SimpleBattlefieldEnv({"atk_num": 11, "def_num": 1, "timelimit": 1})
        env.reset(seed=3)
        obs, _, terminated, truncated, _ = advance(env)
        self.assertEqual(env.get_policy_mapping_fn()("atk10", None), "atk")
        self.assertTrue(env.observation_spaces["atk10"].contains(obs["atk10"]))
        self.assertTrue(truncated["__all__"])
        self.assertFalse(terminated["__all__"])
        self.assertEqual(env.agents, [])

    def test_team_termination_takes_precedence(self):
        env = SimpleBattlefieldEnv({"timelimit": 1})
        env.reset(seed=4)
        for unit in env.sim.atk_units[:2]:
            unit.hp = 0
        _, _, terminated, truncated, _ = advance(env)
        self.assertTrue(terminated["__all__"])
        self.assertFalse(truncated["__all__"])
        self.assertEqual(env.agents, [])


class TrainingTest(unittest.TestCase):
    def test_ppo_updates_both_modules(self):
        self.check_update("asymmetric", False)

    def test_symmetric_shared(self):
        self.check_update("symmetric", True)

    def test_symmetric_separate(self):
        self.check_update("symmetric", False)

    def test_asymmetric_shared(self):
        self.check_update("asymmetric", True)

    def check_update(self, mode, shared):
        train, simulation = load_configs()
        train["environment"]["env_config"]["render"] = False
        simulation.update(timelimit=8, battle_mode=mode, share_policy=shared)
        config = get_algorithm_config(
            train, SimpleBattlefieldEnv, simulation, LogCallbacks
        )
        self.assertTrue(config.enable_rl_module_and_learner)
        self.assertTrue(config.enable_env_runner_and_connector_v2)
        config.validate()
        runner = MultiAgentEnvRunner(config=config)
        self.addCleanup(runner.stop)
        episodes = runner.sample(num_timesteps=32)
        learner = config.build_learner(spaces=runner.get_spaces())
        self.addCleanup(learner.shutdown)
        modules = ("common",) if shared else ("atk", "def")
        self.assertEqual(set(config.policies), set(modules))
        before = {
            m: [p.detach().clone() for p in learner.module[m].parameters()]
            for m in modules
        }
        learner.update(episodes=episodes)
        for m in modules:
            params = list(learner.module[m].parameters())
            self.assertTrue(all(torch.isfinite(p).all() for p in params))
            self.assertTrue(
                any(
                    not torch.equal(old, p)
                    for old, p in zip(before[m], params, strict=True)
                )
            )


if __name__ == "__main__":
    unittest.main()
