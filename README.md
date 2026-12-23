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

## 実装と設定の注意点

- 環境の入出力を `kodoku/env.py`、観測順を `observation.py`、報酬を `reward.py` で管理します。
  戦闘の進行、数値計算、描画はそれぞれ `simulator/engine.py`、`physics.py`、`renderer.py` が担当します。
- 学習設定の最上位とシミュレーション設定で未定義のキーを指定するとエラーになります。
  `environment.env_config` の値はシミュレーション設定より優先されます。
  描画時の待ち時間は `render_delay_ms` で指定できます（既定値は1ミリ秒）。
- `ATK_APPROACH` は従来の挙動を維持し、0を返します。
- オプションの自己対戦で `compute_match_results` に渡すのは新たに完了した対戦だけです。
  集計すると割り当てを解放し、戦略の組ごとに直近 `history_limit` 件（既定1,000件）の結果を残します。
  中断した対戦は `discard_episode(episode_id)` で解放します。

## テストと計測

リポジトリ直下から実行します。単体テストだけを実行する場合は pytest に
`kodoku_samples/tests/unit` を指定します。全件実行時には CPU で両陣営の PPO 更新も確認します。

```sh
docker compose exec rayrl python -m pytest -q
docker compose exec rayrl ruff check kodoku_samples
docker compose exec rayrl ruff format --check kodoku_samples
docker compose exec rayrl mypy kodoku_samples
docker compose exec -e PYTHONPATH=/app/kodoku_samples rayrl python kodoku_samples/benchmarks/battlefield.py
```

ベンチマークは固定シードで全員の行動をゼロにし、描画なしで3回の中央値を表示します。
`step` は観測生成を含み、`obs` は観測生成単体です。学習や初期化の時間は含みません。
`peak` は初期化後の100ステップを tracemalloc で測ったピークです。
観測順を保持する固定配列（総数 N に対して N² 個の整数）やプロセス全体の使用量は含みません。
