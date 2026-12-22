# ray trial and error
-----

## About
- 以下のソースコードを改造
- kodoku_samples
  - [KODOKU](https://github.com/Kajune/KODOKU)
- ray_examples
  - [Examples](https://docs.ray.io/en/latest/rllib/rllib-examples.html#examples)

## Installation

Docker Compose v2 以降を使用します。Dockerfile の作業ディレクトリは `/app` です。
`compose.yaml` でソースをマウントし、コンテナ内のシステム Python で実行します。
PyTorch は CPU 版です。OpenCV の画面表示には WSLg などの X11 環境が必要です。

| 操作 | コマンド |
| --- | --- |
| 初回起動・依存関係変更後の再ビルド | `./docker_build.sh` |
| 起動 | `./docker_up.sh` |
| シェルを開く | `docker compose exec rayrl bash` |
| 停止 | `./docker_stop.sh` |
| 停止してコンテナとネットワークを削除 | `./docker_down.sh` |

起動後は `sleep infinity` で待機します。学習は以下のスクリプトで開始します。
コンテナ内だけに保存したログやチェックポイントは削除・再作成前に退避してください。

## Execution
- kodoku_samples
  - OldAPIStackで安定して実行可能
  - manual
    - `./run_kodoku_main.sh`
  - ray_tune
    - `./run_kodoku_main_tune.sh`
  - ray_tune custom experiment
    - `./run_kodoku_main_tune_custom.sh`
  - NewAPIStackにする方法
    - kodoku_samples/main.pyのimportをLogCallbacksNewAPIに変更
    - kodoku_samples/kodoku/trainer.pyの以下をTrueに変更
      ```
      enable_env_runner_and_connector_v2=True,
      enable_rl_module_and_learner=True,
      ```
    - NewAPIStackは厳格になっておりterminatedされたagentがobsに含まれるバグにより落ちる
- ray_examples
  - 既定のサンプルを実行する場合は `./run_ray_example.sh`
  - ファイル名と引数を指定する例
    - `./run_ray_example.sh pretraining_single_agent_training_multi_agent.py --num-agents 2`

## Bug fix
- see issues
