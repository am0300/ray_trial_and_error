"""勝敗スコアを使ったPPOのWoLF型学習率制御。"""

from collections.abc import Iterable
from math import isfinite
from typing import Any

from ray.rllib.algorithms.ppo.torch.ppo_torch_learner import PPOTorchLearner

from kodoku.config import WolfConfig

type Rates = dict[str, dict[str, float]]


def lr_scale(config: WolfConfig, values: dict[str, float]) -> float:
    """最低試合数が揃うまでは倍率を1に固定する。"""
    if not config.enabled or values.get("window_matches", 0) < config.min_episodes:
        return 1.0
    score = values[config.metric]
    if score >= config.winning_threshold:
        return config.winning_lr_scale
    if score <= config.losing_threshold:
        return config.losing_lr_scale
    return config.neutral_lr_scale


class WolfLearner(PPOTorchLearner):
    """RLlibが学習率を更新するたびに、最新の基準値へ倍率を一度だけ適用する。"""

    @staticmethod
    def _set_optimizer_lr(optimizer: Any, lr: float) -> None:
        # Ray 2.61のTorchLearnerで初期化とスケジュール更新の両方が通る。
        for group in optimizer.param_groups:
            group["wolf_base_lr"] = float(lr)
            group["lr"] = float(lr) * group.get("wolf_scale", 1.0)

    def apply_scales(self, scales: dict[str, float]) -> Rates:
        """次回更新用の倍率と実際の学習率を記録する。"""
        rates: Rates = {}
        for module, scale in scales.items():
            for _, optimizer in self.get_optimizers_for_module(module):
                for group in optimizer.param_groups:
                    base = group["wolf_base_lr"]
                    group["wolf_scale"] = scale
                    group["lr"] = base * scale
                    rates[module] = dict(
                        base_lr=base, lr_scale=scale, effective_lr=group["lr"]
                    )
        return rates


def update_learners(group: Any, scales: dict[str, float]) -> Rates:
    """倍率だけを全Learnerへ配信し、適用結果が一致することを確認する。"""

    if any(not isfinite(v) or v <= 0 for v in scales.values()):
        raise ValueError("学習率の倍率は有限の正数にしてください")

    def apply(learner: WolfLearner) -> Rates:
        return learner.apply_scales(scales)

    return _checked_rates(group.foreach_learner(apply))


def _checked_rates(responses: Iterable[Any]) -> Rates:
    """失敗したワーカーの例外を優先し、全員の学習率が一致した場合だけ返す。"""
    rates = None
    for response in responses:
        if not response.ok:
            raise response.get()
        current = response.get()
        if rates is not None and current != rates:
            raise RuntimeError("Learner間でWoLFの学習率が一致しません")
        rates = current
    if rates is None:
        raise RuntimeError("Learnerから応答がありません")
    return rates
