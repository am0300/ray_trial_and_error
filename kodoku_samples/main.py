"""非対称 Multi Agent 強化学習の実行."""

import json

from kodoku.config_loader import load_configs
from kodoku.env import SimpleBattlefieldEnv
from kodoku.trainer import KODOKUTrainer
from kodoku.utils import LogCallbacksOldAPI as LogCallbacks

# from kodoku.utils import LogCallbacksNewAPI as LogCallbacks


def callback(trainer: KODOKUTrainer, epoch: int, result: dict):
    log = trainer.log()
    json.dump(log, open("./log_dir/latest_log.json", "w"), indent=2)


if __name__ == "__main__":
    train_config, simulation_config = load_configs()
    trainer = KODOKUTrainer(
        log_dir="./log_dir",
        env_class=SimpleBattlefieldEnv,
        callbacks=LogCallbacks,
        train_config=train_config,
        env_config=simulation_config,
    )

    trainer.train(10, epoch_callback=callback)
    trainer.evaluate()
    trainer.shutdown()
