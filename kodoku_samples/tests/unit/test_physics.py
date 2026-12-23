"""接近報酬の符号、撃破と両バックエンドの一致を確認する。"""

import numpy as np
import pytest

from kodoku.env import SimpleBattlefieldEnv


@pytest.mark.parametrize(
    ("x", "action", "progress"),
    [(1.0, -1, 0.1), (1.0, 1, -0.1), (1.0, 0, 0), (0.53, -1, 0.03), (0.3, -1, 0)],
)
@pytest.mark.parametrize("scale", [0.0, 1.0, 2.0])
def test_progress(x, action, progress, scale):
    env = SimpleBattlefieldEnv(
        dict(atk_num=1, def_num=1, atk_unit_speed=0.1, approach_reward_scale=scale)
    )
    env.reset(seed=5)
    env.sim.atk_units[0].pos = [x, 0]
    env.sim.def_units[0].pos = [0, 1]
    _, rewards, _, _, _ = env.step({"atk0": np.array([action, 0]), "def0": np.zeros(2)})
    expected = scale * progress / 1.5
    assert env.events["ATK_APPROACH"] == pytest.approx(expected)
    assert rewards["atk0"] == pytest.approx(expected - 0.001 + float(x <= 0.53))
    assert rewards["def0"] == -rewards["atk0"]


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_killed_agent_neither_moves_nor_grants_progress(backend):
    env = SimpleBattlefieldEnv(
        dict(def_num=1, def_unit_power=2, physics_backend=backend)
    )
    env.reset(seed=3)
    env.sim.atk_units[0].pos = env.sim.def_units[0].pos = [0.8, 0.5]
    actions = {name: np.zeros(2) for name in env.agents}
    actions["atk0"][0] = -1
    obs, _, term, _, _ = env.step(actions)
    assert term["atk0"] and "atk0" not in obs
    assert env.events["ATK_APPROACH"] == 0
    np.testing.assert_array_equal(env.sim.atk_units[0].pos, [0.8, 0.5])


def test_backends_agree_in_combat():
    envs = [
        SimpleBattlefieldEnv(
            dict(
                physics_backend=backend,
                atk_num=11,
                def_num=7,
                atk_spawn_line=0.5,
                def_spawn_line=1.5,
                atk_unit_range=0.4,
                def_unit_range=0.4,
            )
        )
        for backend in ("numpy", "numba")
    ]
    for env in envs:
        env.reset(seed=42)
    rng = np.random.default_rng(1)
    for _ in range(40):
        actions = {
            name: rng.uniform(-1, 1, 2).astype(np.float32) for name in envs[0].agents
        }
        left, right = [env.step(actions) for env in envs]
        assert left[2:] == right[2:]
        assert left[1] == pytest.approx(right[1])
        assert left[0].keys() == right[0].keys()
        for name, obs in left[0].items():
            np.testing.assert_allclose(obs, right[0][name], atol=1e-6)
        if left[2]["__all__"]:
            break
