"""Multi Agent 強化学習の実行."""

import json
from datetime import UTC, datetime
from pathlib import Path

from kodoku.config import load_configs, load_self_play_config
from kodoku.env import SimpleBattlefieldEnv
from kodoku.self_play.callbacks import LogCallbacks
from kodoku.trainer import KODOKUTrainer


def callback(trainer: KODOKUTrainer, epoch: int, result: dict) -> None:
    """最後の反復を標準JSONで記録する。"""
    path = trainer.log_dir / "latest_log.json"
    path.write_text(
        json.dumps(trainer.log(), indent=2, allow_nan=False), encoding="utf-8"
    )


def main() -> None:
    """YAMLの設定を読み込んで学習を開始する。"""
    train_config, simulation_config = load_configs()
    trainer = KODOKUTrainer(
        log_dir="./log_dir",
        env_class=SimpleBattlefieldEnv,
        callbacks=LogCallbacks,
        train_config=train_config,
        env_config=simulation_config,
        self_play_config=load_self_play_config(),
    )

    try:
        trainer.train(10, epoch_callback=callback)
        run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        output = Path(__file__).resolve().parent / "checkpoints" / run_id
        for team in ("atk", "def"):
            trainer.save_team_weights(output / f"{team}.npz", team)
        print(f"陣営別の初期重みを保存しました: {output}")
        trainer.evaluate()
    finally:
        trainer.shutdown()


if __name__ == "__main__":
    main()
