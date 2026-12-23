"""移行前の観測順序、報酬、シードの回帰テスト。"""

import numpy as np
import pytest

from kodoku.env import SimpleBattlefieldEnv


@pytest.mark.parametrize(("attackers", "defenders"), [(1, 1), (4, 3), (11, 2)])
def test_observation_order_and_snapshot(attackers, defenders):
    env = SimpleBattlefieldEnv({"atk_num": attackers, "def_num": defenders})
    observations, _ = env.reset(seed=123)
    for allies, enemies in [
        (env.sim.atk_units, env.sim.def_units),
        (env.sim.def_units, env.sim.atk_units),
    ]:
        for i, unit in enumerate(allies):
            order = allies[i:] + allies[:i] + enemies
            expected = np.array(
                [
                    (
                        u.pos[0] / env.sim.depth,
                        u.pos[1] / env.sim.width,
                        u.hp / u.max_hp,
                    )
                    for u in order
                ],
                dtype=np.float32,
            )
            np.testing.assert_array_equal(observations[unit.name], expected.ravel())
    before = observations["atk0"].copy()
    env.step({a: np.ones(2, dtype=np.float32) for a in observations})
    np.testing.assert_array_equal(observations["atk0"], before)
    np.testing.assert_array_equal(env.reset(seed=123)[0]["atk0"], before)


def test_breach_reward_and_terminal_flags():
    env = SimpleBattlefieldEnv(
        {"timelimit": 10, "def_unit_power": 0.0, "atk_unit_power": 0.0}
    )
    env.reset(seed=20)
    for unit in env.sim.atk_units:
        unit.pos = np.array([0.1, 0.1])
    obs, rewards, done, timeout, _ = env.step(
        {a: np.zeros(2, dtype=np.float32) for a in env.agents}
    )
    assert not obs and done["__all__"] and not timeout["__all__"]
    assert rewards["atk0"] == pytest.approx(0.95)
    assert rewards["def0"] == pytest.approx(-0.95)
