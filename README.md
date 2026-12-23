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

既定では攻撃側のエージェントは `atk`、防御側は `def` のモジュールを共有します。
`training.train_batch_size_per_learner` は Learner ごとのバッチサイズです。
`rl_module.model_config` でモデルを設定できます。

## 対戦ルールの切り替え

通常学習とTuneの両方で `kodoku_samples/configs/simulation_config.yaml` を使います。
次の例は、既定の設定から両軍を同じ速度の3対3にして方策を共有する場合の変更箇所です。

```yaml
battle_mode: symmetric
share_policy: true
atk_num: 3
def_num: 3
atk_unit_speed: 0.05
def_unit_speed: 0.05
```

| battle_mode | 試合終了（時間切れを除く） | 攻撃側の報酬 |
| --- | --- | --- |
| `asymmetric`（既定） | 攻撃側の初期人数の半数以上が生存して防衛線を突破、または攻撃側の生存数が初期の半数以下 | 撃破差、突破、攻撃側の損耗による敗北、接近、時間経過 |
| `symmetric` | どちらかの生存数が初期の半数以下 | 0.1 ×（敵撃破数 − 味方被撃破数）に勝利で+1、敗北で−1。両軍同時に半数以下なら勝敗分は相殺 |

防御側の報酬は攻撃側と逆符号です。対称戦では防衛線の判定・描画と接近報酬を無効にし、時間経過だけでは得点が動きません。
どちらのルールでも勝敗が決まったステップでは時間切れより勝敗を優先します。

- `battle_mode` を切り替えても、人数・配置・能力値はYAMLの指定を維持します。
- `share_policy: false`（既定）では `atk` と `def` に分け、`true` では両軍で `common` を学習します。どちらのルールでも選択できます。
- 共有時も各ユニットが行動します。自己対戦で複数戦略を使う場合は `common_0` などの候補を共有し、戦略は陣営ごとに抽選します。
- 方策の共有や人数を変えるとモジュール名や観測の次元が変わるため、以前のチェックポイントからの再開には元の設定を使ってください。

## 実装と設定の注意点

- 環境の入出力を `kodoku/env.py`、観測順を `observation.py`、報酬を `reward.py` で管理します。
  戦闘の進行、数値計算、描画はそれぞれ `simulator/engine.py`、`physics.py`、`renderer.py` が担当します。
- 学習設定の最上位とシミュレーション設定で未定義のキーを指定するとエラーになります。
  `environment.env_config` の値はシミュレーション設定より優先されます。
  描画時の待ち時間は `render_delay_ms` で指定できます（既定値は1ミリ秒）。
- `kodoku/training/` に学習処理、`kodoku/self_play/` に戦略と同期処理をまとめました。以前のimportも使えます。
- `simulation_config.yaml` の `approach_reward_scale` は既定で1です。従来の報酬で学習を再開する場合は **0** に設定してください。
  攻撃側の接近報酬は「移動前後の平均残距離の減少量 ÷ (depth − def_line) × 係数」です。
  防衛線を越えた分の残距離は0とし、撃破済みのユニットは最後の位置のまま初期人数に含めます。
  防御側には符号を反転した報酬が入ります。
- `physics_backend` の既定値は `numpy` です。`numba` を選ぶと距離行列を作らずに戦闘の影響を積算します。
  初回コンパイルとライブラリ読み込みに時間とメモリを使います。浮動小数の加算順が異なるため長期の軌跡には差が出る場合があります。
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

Numba版の計測にはベンチマークの末尾に `--backend numba` を付けます。
固定シード、ゼロ行動、描画なし、ウォームアップ後3回の中央値です。
`step` は観測生成を含み、`obs` は観測生成単体です。学習や初期化の時間は含みません。
`init` は初期化とreset直後に残るメモリ、`peak` は別に測った100ステップのピークです。
どちらもtracemallocの追跡対象のみで、プロセス全体のメモリではありません。
最初のNumba計測のinitには遅延インポート分も含みます。

実Rayの結合テストは通常スキップします。Composeの設定変更を反映した後に実行してください。
通常学習の保存・復元・評価、2つのリモートEnvRunner、Tuneでのログとチェックポイントを確認します。

```sh
docker compose up -d --build rayrl
sh scripts/test_cluster.sh
```

## 自己対戦

通常は両陣営がそれぞれ1つのモジュールを使います。自己対戦を有効にするときは
以下の `manager` を `KODOKUTrainer` または `tune_function` の `policy_mapping_manager` に渡します。

```python
from kodoku.self_play.policy import FictitiousSelfPlayManager

manager = FictitiousSelfPlayManager(
    agent_force_mapping_fn=lambda name: "blufor" if name.startswith("atk") else "redfor",
    num_subpolicies=2,
)
```

既定の抽選は一様です。全組が対戦した後に確率を変えるには `subpolicy_priority_fn` を指定します。
入力は青の戦略、赤の戦略、各陣営の平均報酬の順に軸を持つ配列で、出力は行が青、列が赤の非負の重み行列です。
各反復で完了した学習対戦だけを自動集計し、進行中の戦略は維持します。評価対戦は集計しません。
集計件数は学習結果の `self_play_matches` で確認できます。ワーカー障害時の再送や履歴の永続化は行いません。

[フォークとの機能比較](docs/kodoku-comparison.md)
