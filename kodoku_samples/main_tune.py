"""Multi Agent 強化学習の実行."""

from kodoku.config import load_configs, load_self_play_config
from kodoku.env import SimpleBattlefieldEnv
from kodoku.self_play.callbacks import LogCallbacks
from kodoku.training.tune_function import tune_function


def main() -> None:
    """YAMLの設定を読み込んで学習を開始する。"""
    train_config, simulation_config = load_configs()
    tune_function(
        log_dir="./log_dir",
        env_class=SimpleBattlefieldEnv,
        callbacks=LogCallbacks,
        train_config=train_config,
        env_config=simulation_config,
        self_play_config=load_self_play_config(),
    )


if __name__ == "__main__":
    main()
