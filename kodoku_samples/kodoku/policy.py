"""既存のインポートとの互換用。実装は kodoku.self_play.policy にある。"""

from kodoku.self_play.policy import (
    DefaultPolicyMappingManager,
    FictitiousSelfPlayManager,
    PolicyMappingManager,
    Rewards,
    SelfPlayManager,
)

__all__ = [
    "DefaultPolicyMappingManager",
    "FictitiousSelfPlayManager",
    "PolicyMappingManager",
    "Rewards",
    "SelfPlayManager",
]
