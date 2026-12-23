"""既存の実験スクリプトからも同じ実装が使えることを確認する。"""

from kodoku import algorithm, policy, runtime, trainer, tune_function
from kodoku.self_play import policy as current_policy
from kodoku.training import algorithm as current_algorithm
from kodoku.training import runtime as current_runtime
from kodoku.training import trainer as current_trainer
from kodoku.training import tune_function as current_tune


def test_existing_imports():
    assert algorithm.get_algorithm_config is current_algorithm.get_algorithm_config
    assert policy.FictitiousSelfPlayManager is current_policy.FictitiousSelfPlayManager
    assert runtime.ray_session is current_runtime.ray_session
    assert trainer.KODOKUTrainer is current_trainer.KODOKUTrainer
    assert tune_function.tune_function is current_tune.tune_function
