# ray trial and error
-----

## About
- 以下のソースコードを改造
- kodoku_samples
  - [KODOKU](https://github.com/Kajune/KODOKU)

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

## 設定

通常学習、Ray Tune、カスタム実験は、起動時に以下の YAML を読み込みます。

- `kodoku_samples/configs/train_config.yaml` で学習アルゴリズムや学習率を設定します。
- `kodoku_samples/configs/simulation_config.yaml` でフィールド、ユニット、制限時間を設定します。

設定値の変更は次回の実行から反映されます。YAML の編集だけならイメージの再ビルドは不要です。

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

## Bug fix
- see issues
