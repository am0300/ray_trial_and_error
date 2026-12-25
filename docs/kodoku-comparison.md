# KODOKU フォークとの機能比較

比較元は [am0300/KODOKU_NEW-API の master（16c1749）](https://github.com/am0300/KODOKU_NEW-API/tree/16c17490c9b6cc9eba51607f4ae3fd7650d7fcbc) です。
この表はフォークのソースと今回の実装の静的比較です。上流の別ブランチや学習結果の優劣は対象外です。

| 機能 | フォーク | kodoku_samples |
| --- | --- | --- |
| 非対称戦 | sample/main_asym.py | main.py と main_tune.py。既定では攻撃側と防御側のモジュールを分離 |
| 対称戦 | sample/main_sym.py、main_multi.py | `battle_mode: symmetric` で両軍の損耗を判定。`policy_sharing` は陣営別またはユニット別。フォークで時間経過により防御側に加点される部分は、陣営を入れ替えても公平になるよう両軍0に変更 |
| 単一エージェント | SingleAgentTrainer、GymEnv、main_single.py | 専用のラッパーと起動例は未移植 |
| 環境の終了判定 | dones に集約 | 撃破・突破などの終了と時間切れを分離。時間切れ時には最終観測を返す |
| 接近報酬 | sample/sampleEnv.py の防衛戦で移動後の座標同士を比較し、常に0 | 移動前後の残距離を比較。係数0で元の挙動 |
| 自己対戦 | SelfPlayManager、FictitiousSelfPlayManager、main_wolf.py | 同名のマネージャーを任意指定。学習側で対戦を集計し、EnvRunnerへ抽選確率を配信 |
| WoLF | ScheduleScaler と学習率変更の例 | 勝率または引き分け込みスコアで倍率を決定。PPOの固定・可変学習率に対応 |
| 重みと学習再開 | pickleで保存。異名の方策へ読み込む load_alternative_policy あり | RLModule単位とAlgorithm全体を保存・復元。`initial_weights` で別名の方策へ単体RLModuleの重みを移植。旧pickleの直接読み込みは未対応 |
| 設定と実験 | train_config.json、各サンプルのconfig_fn | YAMLを3ファイルに分離。通常学習とTuneで設定を共有 |
| 数値計算 | ユニット単位で更新 | 陣営ごとの配列を一括更新。距離と攻撃計算はNumPyまたはNumba |

## 未対応の項目

単一エージェント専用のサンプルと両陣営で同じパラメータを更新する学習は対象外です。
