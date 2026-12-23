"""自己対戦設定と戦場の構成から戦略を選択する。"""

from kodoku.schemas import SelfPlayConfig
from kodoku.self_play.policy import FictitiousSelfPlayManager, SelfPlayManager


def force_for(agent_id: str) -> str:
    """攻撃側を青、防御側を赤として対戦行列に対応付ける。"""
    if agent_id.startswith("atk"):
        return "blufor"
    if agent_id.startswith("def"):
        return "redfor"
    raise ValueError(f"Unknown agent: {agent_id}")


def create_manager(
    settings: SelfPlayConfig, *, shared: bool
) -> FictitiousSelfPlayManager | None:
    """同一方策しか使えない構成では勝敗による学習率制御を禁止する。"""
    if settings.mode == "disabled":
        return None
    if settings.wolf.enabled and shared and settings.num_subpolicies == 1:
        raise ValueError("WoLFで方策を共有するには2戦略以上が必要です")
    if settings.mode == "self_play":
        return SelfPlayManager(force_for, history_limit=settings.history_limit)
    return FictitiousSelfPlayManager(
        force_for, settings.num_subpolicies, history_limit=settings.history_limit
    )
