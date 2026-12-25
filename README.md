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
| 初回起動・依存関係変更後の再ビルド | `docker compose up --build -d` |
| 起動 | `docker compose up -d` |
| シェルを開く | `docker compose exec rayrl bash` |
| 停止 | `docker compose stop rayrl` |
| 停止してコンテナとネットワークを削除 | `docker compose down` |

従来の `docker_build.sh`、`docker_up.sh`、`docker_stop.sh`、`docker_down.sh` は上表のコマンドに移行しました。
起動後は `sleep infinity` で待機します。学習は以下のスクリプトで開始します。
コンテナ内だけに保存したログやチェックポイントは削除・再作成前に退避してください。

## 設定

通常学習と Ray Tune は、起動時に以下の YAML を読み込みます。

- `kodoku_samples/configs/train_config.yaml` で学習アルゴリズムや学習率を設定します。
- `kodoku_samples/configs/simulation_config.yaml` でフィールド、ユニット、制限時間を設定します。
- `kodoku_samples/configs/self_play_config.yaml` で自己対戦、勝敗集計、WoLFを設定します。

設定値の変更は次回の実行から反映されます。YAML の編集だけならイメージの再ビルドは不要です。

## Execution

Ray 2.61.0 の RLModule、Learner、EnvRunner、ConnectorV2 を使います。
依存関係の更新後は `docker compose up --build -d` で再ビルドしてください。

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
次の例は、既定の設定から両軍を同じ速度の3対3にして陣営ごとに方策を学習する場合の変更箇所です。

```yaml
battle_mode: symmetric
policy_sharing: team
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

## 方策の割り当てと初期重み

`simulation_config.yaml` の `policy_sharing` はどちらの対戦ルールでも指定できます。

| 設定 | 4対3でのRLModule ID | 通常学習のモデル数 |
| --- | --- | ---: |
| `team`（既定） | `atk`、`def` | 2 |
| `individual` | `atk0`〜`atk3`、`def0`〜`def2` | 7 |

各ユニットは自分の観測から行動を決めます。`individual` でも報酬は陣営内で共通です。
旧設定の `share_policy: false` は `policy_sharing: team` へ変更してください。
`share_policy` キーと両陣営で重みを共有する `all` は受け付けません。

### 陣営別の初期重み

通常学習の `main.py` は学習終了時に `kodoku_samples/checkpoints/<UTC日時>/atk.npz` と
`def.npz` を保存します。Composeで起動した場合もホスト側に残ります。
各ファイルは方策と価値関数のパラメータを含むKODOKU用のNumPyアーカイブです。
`team` では1方策、`individual` では陣営の人数分の方策を格納します。
`fictitious_self_play` では各方策の全戦略が含まれます。

通常学習・Tune共通で、`train_config.yaml` に陣営ごとに1ファイルを指定します。
以下は過去の2つの実験から攻撃側と防御側を選ぶ例です。日時の部分は実際の保存先に変更してください。

```yaml
initial_weights:
  atk: kodoku_samples/checkpoints/<実験A>/atk.npz
  def: kodoku_samples/checkpoints/<実験B>/def.npz

multi_agent:
  policies_to_train: null
```

- キーは `atk` と `def` のみです。省略または `null` の陣営は新規初期化します。相対パスは起動時の作業ディレクトリ（Composeでは `/app`）が基準です。Tuneの試行からも参照できる場所を指定してください。
- 陣営名以外のIDが一致すれば、同じファイルで両陣営を独立して初期化できます。例えば `atk0_1` は `def0_1` に対応します。ユニット番号・戦略番号・パラメータ名・形状・型が一致しない場合は、どちらの陣営にも適用せずエラーにします。観測の意味や順序までは検証しません。
- `policies_to_train` は学習するモジュールIDのリストです。全方策なら `null`、攻撃側だけなら通常の `team` で `[atk]`、4対3の `individual` で `[atk0, atk1, atk2, atk3]` です。複数戦略では `atk0_1` など戦略番号を含めます。
- Pythonで個別に保存する場合は `trainer.save_team_weights("atk.npz", "atk")` を使います。保存先が既にある場合は置き換えます。

### RLlibのチェックポイントとの使い分け

`save_module` と `load_module` は単体RLModuleの保存・復元用です。
Optimizerや学習回数を含む再開には `save_checkpoint` と `load_checkpoint` を使います。
Tuneは引き続きRLlib標準のチェックポイントを保存します。
標準の保存ディレクトリは `initial_weights` に直接指定できません。
復元したAlgorithmから次のように陣営ごとのファイルを書き出せます。

```python
from kodoku.weights import save_team_weights

save_team_weights(algorithm, "atk.npz", "atk")
save_team_weights(algorithm, "def.npz", "def")
```

## コードの読み方

起点は通常学習の `kodoku_samples/main.py` と Tune の `main_tune.py` です。
以下は `kodoku_samples/` からの相対パスです。

| 確認したい処理 | ファイル |
| --- | --- |
| YAMLの読み込みと入力チェック | `kodoku/config.py` |
| RLlibの設定、Rayの開始と終了 | `kodoku/algorithm.py` |
| 学習ループ、ログ、保存・復元 | `kodoku/trainer.py` |
| 陣営別の重みの保存と初期化 | `kodoku/weights.py` |
| Tuneの試行とチェックポイント | `kodoku/tune_function.py` |
| 対戦の進行、観測、報酬と勝敗 | `kodoku/env.py`、`observation.py`、`reward.py` |
| 戦場の状態、戦闘計算、描画 | `simulator/engine.py`、`objects.py`、`physics.py`、`jit.py`、`renderer.py` |
| 戦略選択、試合の同期、統計、学習率制御 | `kodoku/self_play/` |

学習処理は公開モジュールに集約しました。内部の `kodoku.training.algorithm`、`kodoku.training.trainer`、
`kodoku.training.tune_function` を直接使用していた場合は、import から `training.` を除いてください。
`kodoku.runtime` と `kodoku.policy` は既存の実験コード向けの読み込み口です。

## 実装と設定の注意点

- 学習中は陣営ごとに状態を配列で保持します。`atk_units` や `def_units` で個別のユニットにアクセスした時点で、同じ配列を参照するオブジェクトを作ります。
- 学習設定の最上位とシミュレーション設定で未定義のキーを指定するとエラーになります。
  `environment.env_config` の値はシミュレーション設定より優先されます。
  描画時の待ち時間は `render_delay_ms` で指定できます（既定値は1ミリ秒）。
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
`kodoku_samples/tests/unit` を指定します。`kodoku_samples/tests/test_rllib.py` では CPU で両陣営の PPO 更新、分割された対戦の回収、WoLF の学習率を確認します。
Ruff の C901 で関数ごとの循環的複雑度を6以下に保ちます。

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

## 自己対戦とWoLF

通常学習とTuneの両方が `configs/self_play_config.yaml` を読みます。既定値は
`mode: disabled` と `wolf.enabled: false` です。自己対戦を無効にしても試合結果は集計します。

| mode | num_subpolicies | 使用する方策 |
| --- | --- | --- |
| disabled | 1 | 通常のマルチエージェント学習 |
| self_play | 1 | 各陣営の固定戦略 |
| fictitious_self_play | 1以上 | 両陣営が対戦開始時に戦略を一様抽選。試合中は固定 |

### WoLFを試す

以下を
`self_play_config.yaml` に設定します。省略した項目には既定値が入ります。

```yaml
mode: self_play
statistics:
  window_size: 100
  draw_score: 0.5
wolf:
  enabled: true
  metric: score_rate
  min_episodes: 20
  winning_threshold: 0.55
  losing_threshold: 0.45
  winning_lr_scale: 0.25
  neutral_lr_scale: 1.0
  losing_lr_scale: 1.0
```

PPO（PyTorch）の学習率に倍率を掛けるWoLF型の制御です。WoLF-PHCの平均戦略との比較は行いません。
各モジュールが対戦した直近100試合のうち、勝ちを1、負けを0、引き分けを0.5として平均します。
`metric: win_rate` では勝ち数を全試合数で割ります。履歴上限 `history_limit` は既定で戦略の組ごとに1,000件です。

- 完了した試合が20件未満なら倍率は1。以降は55%以上で勝勢、45%以下で劣勢、それ以外は拮抗です。
- 基準学習率が0.0004の場合、勝勢では0.0001、拮抗・劣勢では0.0004です。
  倍率は反復終了時に決め、次の更新に使います。スケジュール変更時も最新の基準値から計算します。
- `team` と `individual` のどちらでもWoLFを使用できます。試合数は対戦ごとに1回、成績は参加したモジュールごとに1回記録します。評価試合は除外します。
- 直近の統計と試合数はプロセス内で保持し、チェックポイントから再起動すると集計を再開します。
  履歴自体は復元されません。

### 勝敗の記録

非対称戦は突破で攻撃側、攻撃側損耗または時間切れで防御側の勝利です。
対称戦は相手側の生存数が初期の半数以下になると勝利し、時間切れは引き分けです。
両陣営が同時に勝利条件を満たすと引き分けです。勝敗条件は時間切れに優先します。
時間切れはRLlibには引き続き `truncated` として返し、集計のための追加報酬は与えません。

### TensorBoard

コンテナ内で `tensorboard --logdir /app/log_dir` を実行します。Tuneのタグには
`ray/tune/` が付きます。通常学習では `latest_log.json` にも直近の統計が入ります。

| タグ | 内容 |
| --- | --- |
| battle/atk_win_rate、def_win_rate、draw_rate | 直近の陣営別勝率と引き分け率 |
| battle/matches_total、episode_length_mean | 累計の試合数、直近の平均ステップ数 |
| battle/breach_rate、timeout_rate、atk_extinct_rate、def_extinct_rate | 終了時の突破、時間切れ、各陣営の損耗条件の成立率 |
| self_play/モジュールID/win_rate、score_rate、return_mean | 純勝率、引き分け込みスコア、エージェントのリターン合計の試合平均 |
| self_play/モジュールID/matches、window_matches | 累計の対象試合数、現在の集計件数 |
| wolf/モジュールID/base_lr、lr_scale、effective_lr | 次の更新の基準学習率、倍率、適用後の学習率 |

未完了の試合は含みません。既定の500ステップ制限では、最初の数反復は試合数が0になることがあります。

### Pythonで抽選方法を変更する場合

YAMLの `mode` は `disabled` にして、以下の `manager` を `KODOKUTrainer` または `tune_function` の `policy_mapping_manager` に渡します。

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

### 自己対戦の処理と計測

戦略の生成と抽選は `policy.py`、試合の回収と同期は `callbacks.py`、移動統計は `statistics.py`、学習率制御は `wolf.py` にあります。
EnvRunnerはユニットのリターンをモジュール別に合計し、複数の区間に登場するユニットを一度だけ数えます。
一様抽選では通常、戦略数の二乗に比例する確率表と履歴を作りません。
`p` や `match_results` を直接参照すると対応する表を確保します。履歴は確保後の試合から記録されます。

リポジトリ直下から次のコマンドで計測できます。

```sh
PYTHONPATH=kodoku_samples python kodoku_samples/benchmarks/self_play.py
```

固定の模擬エピソードを1試合ずつ500回処理し、3セットの中央値を1試合あたりに換算します。
サイズは1件入りリストをpickleのprotocol 5で直列化した値です。直列化時間、実際の通信、PPOの学習時間は計測に含みません。
Python 3.12、CPU、`team`、各陣営3戦略、100対100の一例では、収集・集計が78.1 µs、サイズが196 Bでした。
`individual` では参加モジュール数に応じて記録するリターンの数も増えます。

[フォークとの機能比較](docs/kodoku-comparison.md)
