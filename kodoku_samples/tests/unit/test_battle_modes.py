"""対戦ルールごとの終了条件・勝敗・報酬。"""

import numpy as np
import pytest
from pydantic import ValidationError

from kodoku.config import Config
from kodoku.env import SimpleBattlefieldEnv
from kodoku.reward import MatchOutcome as O
from kodoku.reward import finish


def battlefield(**options):
    config = dict(
        battle_mode="symmetric",
        atk_num=4,
        def_num=4,
        atk_unit_speed=0.05,
        def_unit_speed=0.05,
        atk_unit_range=0.1,
        def_unit_range=0.1,
    )
    env = SimpleBattlefieldEnv({**config, **options})
    env.reset(seed=9)
    return env


def advance(env):
    return env.step({name: np.zeros(2, dtype=np.float32) for name in env.agents})


@pytest.mark.parametrize(
    ("attack", "defense", "score"), [(1, 0, 1.2), (0, 1, -1.2), (1, 1, 0)]
)
def test_simultaneous_combat_on_final_step(attack, defense, score):
    env = battlefield(atk_unit_power=attack, def_unit_power=defense, timelimit=1)
    # 4体中2体が同じ場所で撃ち合い、残りの2体は離れている。
    for team in (env.sim.attackers, env.sim.defenders):
        team.state.pos[:2] = [[1, 0.1], [1, 0.9]]
    obs, reward, done, truncated, _ = advance(env)
    assert not obs and all(done.values()) and not any(truncated.values())
    assert reward["atk0"] == pytest.approx(score)
    assert reward["def0"] == pytest.approx(-score)


@pytest.mark.parametrize("sharing", ["team", "individual"])
def test_line_is_ignored_even_after_crossing(sharing):
    env = battlefield(policy_sharing=sharing, timelimit=2)
    env.sim.attackers.state.pos[:] = [0.51, 0]
    env.sim.defenders.state.pos[:] = [0, 1]
    actions = {name: np.array([-1, 0]) for name in env.agents}
    obs, rewards, done, timeout, _ = env.step(actions)
    assert obs and not done["__all__"] and not timeout["__all__"]
    assert "ATK_BREACH" not in env.events
    assert env.events["ATK_APPROACH"] == 0 and not any(rewards.values())
    obs, _, done, timeout, _ = advance(env)
    assert obs and timeout["__all__"] and not done["__all__"]


def test_asymmetric_defender_losses_do_not_end_match():
    env = battlefield(battle_mode="asymmetric")
    env.sim.defenders.state.hp[:2] = 0
    _, _, done, _, _ = advance(env)
    assert env.events["DEF_EXTINCT"] and not done["__all__"]


def test_odd_team_size():
    env = battlefield(def_num=3)
    env.sim.defenders.state.hp[0] = 0
    assert not advance(env)[2]["__all__"]
    env.sim.defenders.state.hp[1] = 0
    assert advance(env)[2]["__all__"]


def test_defaults_and_validation():
    assert Config().battle_mode == "asymmetric" and Config().policy_sharing == "team"
    with pytest.raises(ValidationError):
        Config(battle_mode="sym")


@pytest.mark.parametrize(
    ("line", "events", "expected"),
    [
        (True, ["ATK_BREACH"], O.ATTACKER_WIN),
        (True, ["ATK_EXTINCT"], O.DEFENDER_WIN),
        (True, ["DEF_EXTINCT"], None),
        (True, ["ATK_BREACH", "ATK_EXTINCT"], O.DRAW),
        (True, ["TIMELIMIT"], O.DEFENDER_WIN),
        (False, ["TIMELIMIT"], O.DRAW),
        (False, ["ATK_EXTINCT"], O.DEFENDER_WIN),
        (False, ["DEF_EXTINCT"], O.ATTACKER_WIN),
        (False, ["ATK_EXTINCT", "DEF_EXTINCT"], O.DRAW),
        (False, ["ATK_BREACH"], None),
        (False, ["TIMELIMIT", "DEF_EXTINCT"], O.ATTACKER_WIN),
        (True, ["TIMELIMIT", "ATK_BREACH"], O.ATTACKER_WIN),
    ],
)
def test_finish(line, events, expected):
    result = finish(dict.fromkeys(events, 1), defense_line=line, length=11)
    if expected is None:
        assert result is None
    else:
        assert result.outcome == expected and result.length == 11
        assert result.timeout == (events == ["TIMELIMIT"])
