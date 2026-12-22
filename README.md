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

通常学習と Ray Tune は、起動時に以下の YAML を読み込みます。

- `kodoku_samples/configs/train_config.yaml` で学習アルゴリズムや学習率を設定します。
- `kodoku_samples/configs/simulation_config.yaml` でフィールド、ユニット、制限時間を設定します。

設定値の変更は次回の実行から反映されます。YAML の編集だけならイメージの再ビルドは不要です。

## Execution

Ray 2.61.0 の RLModule、Learner、EnvRunner、ConnectorV2 を使います。
依存関係の更新後は `./docker_build.sh` で再ビルドしてください。

- `./run_kodoku_main.sh` は PPO を10イテレーション学習し、最後に評価します。
  `/app/log_dir/latest_log.json` に直近のイベント集計とモジュール別の平均リターンを保存します。
  エピソードが完了しない区間ではリターンが空になる場合があります。
- `./run_kodoku_main_tune.sh` は同じ設定で Tune を実行し、2イテレーションごとと終了時に
  `/app/log_dir` 以下にチェックポイントを保存します。
- `train_config.yaml` の `environment.env_config.render` を `false` にすると描画を停止できます。
  DISPLAY が設定されていない環境では自動的に描画を無効にします。

攻撃側のエージェントは `atk`、防御側は `def` のモジュールを共有します。
`training.train_batch_size_per_learner` は Learner ごとのバッチサイズです。
`rl_module.model_config` でモデルを設定できます。

## Tests

```sh
docker compose exec rayrl python -m unittest discover -s kodoku_samples/tests -t kodoku_samples
```

## Bug fix
- see issues
