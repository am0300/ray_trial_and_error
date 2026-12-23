"""Rayの所有権と学習器の初期化失敗を検証する。"""

from unittest.mock import Mock

import pytest

from kodoku.training import algorithm, trainer


@pytest.mark.parametrize("existing", [True, False])
def test_session_cleanup_on_exception(monkeypatch, existing):
    ray = Mock()
    ray.is_initialized.return_value = existing
    monkeypatch.setattr(algorithm, "ray", ray)
    with pytest.raises(RuntimeError), algorithm.ray_session({"num_cpus": 1}):
        raise RuntimeError
    if existing:
        ray.init.assert_not_called()
        ray.shutdown.assert_not_called()
    else:
        ray.init.assert_called_once_with(num_cpus=1)
        ray.shutdown.assert_called_once_with()


def test_writer_failure_stops_algorithm(monkeypatch):
    config = Mock()
    monkeypatch.setattr(trainer, "get_algorithm_config", Mock(return_value=config))
    monkeypatch.setattr(algorithm, "ray", Mock())
    monkeypatch.setattr(trainer, "SummaryWriter", Mock(side_effect=OSError))
    with pytest.raises(OSError):
        trainer.KODOKUTrainer("unused", Mock(), Mock(), {}, {})
    config.build_algo.return_value.stop.assert_called_once_with()
