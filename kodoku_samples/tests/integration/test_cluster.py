"""実RayでPPO、複数のEnvRunner、Tuneの保存と復元を検証する。"""

import os

import numpy as np
import pytest
import ray

from kodoku.config_loader import load_configs
from kodoku.env import SimpleBattlefieldEnv
from kodoku.schemas import SelfPlayConfig
from kodoku.self_play.policy import FictitiousSelfPlayManager
from kodoku.training.runtime import ray_session
from kodoku.training.trainer import KODOKUTrainer
from kodoku.training.tune_function import tune_function
from kodoku.utils import LogCallbacks

pytestmark = pytest.mark.skipif(
    os.getenv("KODOKU_RUN_CLUSTER") != "1",
    reason="実Rayの結合テストは明示的に有効化する",
)


@pytest.fixture
def settings():
    train, simulation = load_configs()
    train["environment"]["env_config"]["render"] = False
    simulation.update(timelimit=8, atk_num=11, def_num=2)
    with ray_session({"num_cpus": 4, "include_dashboard": False}):
        yield train, simulation


def test_training_restore(tmp_path, settings):
    trainer = KODOKUTrainer(
        str(tmp_path), SimpleBattlefieldEnv, LogCallbacks, *settings
    )
    try:
        trainer.train(1)
        assert trainer.log()["events"]
        path = trainer.save_checkpoint(tmp_path / "checkpoint")
        trainer.load_checkpoint(path)
        assert trainer.evaluate()["env_runners"]["battlefield"]
    finally:
        trainer.shutdown()
    assert ray.is_initialized()


def test_remote_self_play(tmp_path, settings):
    train, simulation = settings
    train["env_runners"].update(num_env_runners=2, num_envs_per_env_runner=1)
    manager = FictitiousSelfPlayManager(
        lambda name: "blufor" if name.startswith("atk") else "redfor",
        2,
        lambda matrix: np.array([[0.0, 1.0], [0.0, 0.0]]),
    )
    trainer = KODOKUTrainer(
        str(tmp_path), SimpleBattlefieldEnv, LogCallbacks, train, simulation, manager
    )
    try:
        algo = trainer.trainer
        for _ in range(8):
            result = algo.train()
            assert result["self_play_matches"] > 0
            if algo.config.policy_mapping_fn.manager.p[0, 1] == 1:
                break
        weights = algo.env_runner_group.foreach_env_runner(
            lambda runner: runner.config.policy_mapping_fn.manager.p,
            local_env_runner=False,
        )
        assert len(weights) == 2
        for matrix in weights:
            np.testing.assert_array_equal(matrix, [[0, 1], [0, 0]])
    finally:
        trainer.shutdown()


def test_tune_callback_and_checkpoint(tmp_path, settings):
    results = tune_function(
        str(tmp_path), SimpleBattlefieldEnv, LogCallbacks, *settings
    )
    assert len(results) == 1
    assert results[0].metrics["env_runners"]["battlefield"]
    assert results[0].checkpoint is not None


def test_wolf_remote_learners(tmp_path, settings):
    """実際の分散Learner 2台で同じ倍率が適用されることを確認する。"""
    train, sim = settings
    train["learners"].update(num_learners=2, num_cpus_per_learner=1)
    train["env_runners"].update(num_env_runners=1)
    sim.update(
        share_policy=False, battle_mode="asymmetric", atk_unit_speed=0, def_unit_speed=0
    )
    options = SelfPlayConfig(
        mode="self_play", wolf={"enabled": True, "min_episodes": 1}
    )
    trainer = KODOKUTrainer(
        str(tmp_path),
        SimpleBattlefieldEnv,
        LogCallbacks,
        train,
        sim,
        self_play_config=options,
    )
    try:
        result = trainer.trainer.train()
        assert result["battle"]["def_win_rate"] == 1
        assert result["wolf"]["def"]["lr_scale"] == 0.25

        def read_lr(learner):
            return learner.get_optimizers_for_module("def")[0][1].param_groups[0]["lr"]

        values = [
            r.get() for r in trainer.trainer.learner_group.foreach_learner(read_lr)
        ]
        assert values == pytest.approx([train["training"]["lr"] * 0.25] * 2)
    finally:
        trainer.shutdown()
