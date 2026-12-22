"""Direct training with the same RLModule configuration used by Tune."""

from math import isfinite
from numbers import Real
from pathlib import Path

import ray
from ray.rllib.utils.metrics import (
    ENV_RUNNER_RESULTS,
    EPISODE_MODULE_RETURN_MEAN,
    LEARNER_RESULTS,
)
from torch.utils.tensorboard import SummaryWriter

from kodoku.algorithm import get_algorithm_config


class KODOKUTrainer:
    def __init__(
        self,
        log_dir,
        env_class,
        callbacks,
        train_config,
        env_config,
        policy_mapping_manager=None,
        ray_config=None,
    ):
        config = get_algorithm_config(
            train_config, env_class, env_config, callbacks, policy_mapping_manager
        )
        self._owns_ray = not ray.is_initialized()
        self.log_dir = Path(log_dir)
        self._log = {}
        if self._owns_ray:
            ray.init(**(ray_config or {}))
        try:
            self.trainer = config.build_algo()
            self.writer = SummaryWriter(log_dir)
        except Exception:
            if self._owns_ray:
                ray.shutdown()
            raise

    def train(self, num_epochs: int, start_epoch: int = 0, epoch_callback=None):
        for epoch in range(start_epoch, num_epochs):
            result = self.trainer.train()
            metrics = result[ENV_RUNNER_RESULTS]
            self._log = {
                "iteration": result["training_iteration"],
                "events": {
                    k: float(v)
                    for k, v in metrics.get("battlefield", {}).items()
                    if isfinite(v)
                },
                "returns": {
                    k: float(v)
                    for k, v in metrics.get(EPISODE_MODULE_RETURN_MEAN, {}).items()
                    if isfinite(v)
                },
            }
            self.log_to_tensorboard(epoch, result)
            print(self._log)
            if epoch_callback is not None:
                epoch_callback(self, epoch, result)

    def log_to_tensorboard(self, epoch, result):
        for module_id, values in result.get(LEARNER_RESULTS, {}).items():
            for key, value in values.items():
                if isinstance(value, Real):
                    self.add_scalar(f"learners/{module_id}/{key}", value, epoch)
        for scope, values in (
            ("train", result),
            ("evaluation", result.get("evaluation", {})),
        ):
            metrics = values.get(ENV_RUNNER_RESULTS, {})
            for key, value in metrics.get(EPISODE_MODULE_RETURN_MEAN, {}).items():
                self.add_scalar(f"{scope}/return/{key}", value, epoch)

    def add_scalar(self, name, value, epoch):
        self.writer.add_scalar(name, value, epoch)

    def add_figure(self, name, figure, epoch):
        self.writer.add_figure(name, figure, epoch)

    def evaluate(self):
        result = self.trainer.evaluate()
        print(
            "Evaluation:",
            result[ENV_RUNNER_RESULTS].get(EPISODE_MODULE_RETURN_MEAN, {}),
        )
        return result

    def shutdown(self):
        try:
            self.trainer.stop()
        finally:
            self.writer.close()
            if self._owns_ray:
                ray.shutdown()

    def log(self):
        return self._log

    def reward(self):
        return self._log.get("returns", {})

    def get_module(self, module_id):
        return self.trainer.get_module(module_id)

    def save_module(self, path, module_id):
        # The sampling module may omit the value network. Save the learner copy.
        destination = str(Path(path).resolve())
        results = self.trainer.learner_group.foreach_learner(
            lambda learner: learner.module[module_id].save_to_path(destination),
            remote_actor_ids=[0],
        )
        response = next(iter(results))
        if not response.ok:
            raise response.get()
        return response.get()

    def load_module(self, path, module_id):
        self.trainer.restore_from_path(
            str(Path(path).resolve()),
            component=f"learner_group/learner/rl_module/{module_id}",
        )

    def save_checkpoint(self, path):
        return self.trainer.save_to_path(str(Path(path).resolve()))

    def load_checkpoint(self, path):
        self.trainer.restore_from_path(str(Path(path).resolve()))
