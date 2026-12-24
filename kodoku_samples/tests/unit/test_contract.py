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


def advance(env):
    return env.step({name: np.zeros(2, dtype=np.float32) for name in env.agents})


def test_eliminated_agent_is_reported_once():
    env = SimpleBattlefieldEnv({})
    env.reset(seed=2)
    env.sim.atk_units[0].hp = 0
    obs, rewards, terminated, _, _ = advance(env)
    assert terminated["atk0"]
    assert not terminated["__all__"]
    assert "atk0" in rewards
    assert "atk0" not in obs
    for field in advance(env):
        assert "atk0" not in field
    assert "atk0" in env.reset()[0]


def test_time_limit_returns_final_observations():
    env = SimpleBattlefieldEnv({"atk_num": 11, "def_num": 1, "timelimit": 1})
    env.reset(seed=3)
    obs, _, terminated, truncated, _ = advance(env)
    assert env.get_policy_mapping_fn()("atk10", None) == "atk"
    assert env.observation_spaces["atk10"].contains(obs["atk10"])
    assert truncated["__all__"]
    assert not terminated["__all__"]
    assert env.agents == []


def test_team_termination_takes_precedence():
    env = SimpleBattlefieldEnv({"timelimit": 1})
    env.reset(seed=4)
    for unit in env.sim.atk_units[:2]:
        unit.hp = 0
    _, _, terminated, truncated, _ = advance(env)
    assert terminated["__all__"]
    assert not truncated["__all__"]
    assert env.agents == []


def test_unit_views_preserve_actions_and_reset():
    env = SimpleBattlefieldEnv({})
    env.reset(seed=1)
    actions = {name: np.array([0.25, 0.5], dtype=np.float32) for name in env.agents}
    env.step(actions)
    old = env.sim.atk_units[0]
    np.testing.assert_array_equal(old.accel, actions["atk0"])
    old.hp = 0.5
    assert env.sim.attackers.state.hp[0] == 0.5
    env.reset(seed=2)
    advance(env)
    assert env.sim.atk_units[0].hp == env.config.atk_unit_hp
    np.testing.assert_array_equal(old.accel, actions["atk0"])
    np.testing.assert_array_equal(env.sim.atk_units[0].accel, [0, 0])
