"""非対称 Multi Agent 強化学習の実行."""

from kodoku.config_loader import load_configs
from kodoku.env import SimpleBattlefieldEnv
from kodoku.tune_function import tune_function
from kodoku.utils import LogCallbacks

if __name__ == "__main__":
    train_config, simulation_config = load_configs()
    tune_function(
        log_dir="./log_dir",
        env_class=SimpleBattlefieldEnv,
        callbacks=LogCallbacks,
        train_config=train_config,
        env_config=simulation_config,
    )
