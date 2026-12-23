"""終了理由と勝敗の優先順位。"""

import pytest

from kodoku.self_play.outcome import MatchOutcome as O
from kodoku.self_play.outcome import finish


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
