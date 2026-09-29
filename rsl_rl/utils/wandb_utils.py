# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import hashlib
import os
from dataclasses import asdict, is_dataclass
from torch.utils.tensorboard import SummaryWriter

try:
    import wandb
except ModuleNotFoundError:
    raise ModuleNotFoundError("wandb package is required to log to Weights and Biases.") from None


_WANDB_TAG_MAX_LENGTH = 64


def _study_tag(namespace: str, value: str) -> str:
    """Build a readable, stable W&B tag that respects its length limit."""
    tag = f"{namespace}:{value}"
    if len(tag) <= _WANDB_TAG_MAX_LENGTH:
        return tag

    digest = hashlib.sha256(tag.encode("utf-8")).hexdigest()[:12]
    readable_length = _WANDB_TAG_MAX_LENGTH - len(digest) - 1
    return f"{tag[:readable_length]}-{digest}"


class WandbSummaryWriter(SummaryWriter):
    """Summary writer for Weights and Biases."""

    def __init__(self, log_dir: str, flush_secs: int, cfg: dict) -> None:
        # TensorBoard receives every scalar immediately, while W&B receives one
        # atomic payload per runner log.  Initializing this before SummaryWriter
        # is important because its constructor may call ``flush``.
        self._wandb_pending: dict[str, float] = {}
        super().__init__(log_dir, flush_secs)

        # Get the run name (prefer explicit config value over log_dir basename)
        run_name = cfg.get("run_name")
        if run_name is None or run_name == "":
            run_name = os.path.split(log_dir)[-1]

        # Get wandb project and entity
        try:
            project = cfg["wandb_project"]
        except KeyError:
            raise KeyError("Please specify wandb_project in the runner config, e.g. legged_gym.") from None
        try:
            entity = os.environ["WANDB_USERNAME"]
        except KeyError:
            entity = None

        # Study metadata is injected by cluster-runner from the approved
        # source-controlled contract. It makes W&B grouping authoritative
        # without encoding experiment semantics only in human run names.
        study_id = os.environ.get("CLUSTER_RUN_STUDY_ID")
        study_run_id = os.environ.get("CLUSTER_RUN_STUDY_RUN_ID")
        study_variant = os.environ.get("CLUSTER_RUN_STUDY_VARIANT")
        init_kwargs = {"project": project, "entity": entity, "name": run_name}
        if study_id:
            init_kwargs["group"] = study_id
            init_kwargs["job_type"] = study_variant or "study-run"
            init_kwargs["tags"] = [
                _study_tag("study", study_id),
                *([_study_tag("study-run", study_run_id)] if study_run_id else []),
                *([_study_tag("variant", study_variant)] if study_variant else []),
            ]

        # Initialize wandb
        wandb.init(**init_kwargs)
        # A resumed, wall-time-sharded run writes each stage to a different
        # checkpoint directory while retaining one logical W&B run.
        wandb.config.update({"log_dir": log_dir}, allow_val_change=True)
        if study_id:
            wandb.config.update({
                "cluster_run_study_id": study_id,
                "cluster_run_study_run_id": study_run_id,
                "cluster_run_study_variant": study_variant,
            })
        wandb.define_metric("Train/environment_steps")
        for namespace in (
            "Train/*",
            "Episode/*",
            "Loss/*",
            "Policy/*",
            "Perf/*",
            "RewardNorm/*",
            "Rnd/*",
            "Entropy/*",
            "Lagrange/*",
            "Critic/*",
            "PPO/*",
            "REPPO/*",
            "WPO/*",
            "DMERLMaxEntWPO/*",
        ):
            wandb.define_metric(
                namespace,
                step_metric="Train/environment_steps",
                step_sync=True,
            )
        wandb.define_metric("Evaluation/environment_steps")
        for namespace in (
            "Evaluation/*",
            "Latent Diagnostics/*",
            "Latent Videos/*",
        ):
            wandb.define_metric(
                namespace,
                step_metric="Evaluation/environment_steps",
                step_sync=True,
            )

    def store_config(self, env_cfg: dict | object, train_cfg: dict, run_semantics: dict | None = None) -> None:
        # Wall-time stages can have different rollout counts, and a resumed
        # experiment can extend its total budget. The full resolved config is
        # also saved per stage. Keep policy/algorithm/environment checks strict.
        wandb.config.update({"runner_cfg": train_cfg}, allow_val_change=True)
        wandb.config.update({"policy_cfg": train_cfg["policy"]})
        wandb.config.update({"alg_cfg": train_cfg["algorithm"]})
        if isinstance(env_cfg, dict):
            serialized_env_cfg = env_cfg
        elif hasattr(env_cfg, "to_dict"):
            serialized_env_cfg = env_cfg.to_dict()
        elif is_dataclass(env_cfg):
            serialized_env_cfg = asdict(env_cfg)
        else:
            serialized_env_cfg = vars(env_cfg) if hasattr(env_cfg, "__dict__") else {"value": str(env_cfg)}
        wandb.config.update({"env_cfg": serialized_env_cfg})
        if run_semantics is not None:
            wandb.config.update({"run_semantics": run_semantics}, allow_val_change=True)

    def add_scalar(
        self,
        tag: str,
        scalar_value: float,
        global_step: int | None = None,
        walltime: float | None = None,
        new_style: bool = False,
    ) -> None:
        super().add_scalar(
            tag,
            scalar_value,
            global_step=global_step,
            walltime=walltime,
            new_style=new_style,
        )
        # Do not pass TensorBoard's iteration as W&B's internal ``_step``.
        # Evaluation/media records also advance ``_step``, and resumed jobs can
        # otherwise attempt to write an older explicit step.  The Logger calls
        # ``commit`` once after it has assembled the complete training row.
        self._wandb_pending[tag] = scalar_value

    def commit(self) -> None:
        """Commit one complete, monotonically ordered W&B history row."""
        if not self._wandb_pending or wandb.run is None:
            return
        payload = dict(self._wandb_pending)
        self._wandb_pending.clear()
        wandb.log(payload)

    def flush(self) -> None:
        self.commit()
        super().flush()

    def stop(self) -> None:
        self.commit()
        wandb.finish()

    def save_model(self, model_path: str, it: int) -> None:
        wandb.save(model_path, base_path=os.path.dirname(model_path))

    def save_file(self, path: str) -> None:
        wandb.save(path, base_path=os.path.dirname(path))
