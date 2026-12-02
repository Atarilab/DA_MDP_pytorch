# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
import torch.nn as nn
import torch.optim as optim
from itertools import chain
from tensordict import TensorDict

from rsl_rl.env import TransitionQueryResult, VecEnv
from rsl_rl.modules import ActorCritic, ActorCriticCNN, ActorCriticRecurrent
from rsl_rl.modules.rnd import RandomNetworkDistillation
from rsl_rl.networks import DiscountedRewardStdNormalizer
from rsl_rl.storage.legacy_rollout_storage import RolloutStorage
from rsl_rl.utils import string_to_callable

from .gaussian_kl import diagonal_gaussian_kl_from_stats
from .timeout_bootstrap import (
    bootstrap_boundary_mask,
    clone_policy_hidden_states,
    restore_policy_hidden_states,
    terminal_observations,
)


class PPO:
    """Proximal Policy Optimization algorithm (https://arxiv.org/abs/1707.06347)."""

    policy: ActorCritic | ActorCriticRecurrent | ActorCriticCNN
    """The actor critic module."""

    def __init__(
        self,
        policy: ActorCritic | ActorCriticRecurrent | ActorCriticCNN,
        storage: RolloutStorage,
        num_learning_epochs: int = 5,
        num_mini_batches: int = 4,
        clip_param: float = 0.2,
        gamma: float = 0.99,
        lam: float = 0.95,
        value_loss_coef: float = 1.0,
        entropy_coef: float = 0.005,
        learning_rate: float = 0.001,
        max_grad_norm: float = 1.0,
        use_clipped_value_loss: bool = True,
        schedule: str = "adaptive",
        desired_kl: float = 0.01,
        normalize_advantage_per_mini_batch: bool = False,
        normalize_rewards: bool = False,
        reward_norm_use_ema: bool = True,
        reward_norm_ema_alpha: float = 0.01,
        reward_norm_gamma: float | None = None,
        reward_norm_eps: float = 1.0e-8,
        reward_norm_clip: float | None = None,
        fresh_transition_updates: bool = False,
        device: str = "cpu",
        # RND parameters
        rnd_cfg: dict | None = None,
        # Symmetry parameters
        symmetry_cfg: dict | None = None,
        # Distributed training parameters
        multi_gpu_cfg: dict | None = None,
    ) -> None:
        # Device-related parameters
        self.device = device
        self.is_multi_gpu = multi_gpu_cfg is not None

        # Multi-GPU parameters
        if multi_gpu_cfg is not None:
            self.gpu_global_rank = multi_gpu_cfg["global_rank"]
            self.gpu_world_size = multi_gpu_cfg["world_size"]
        else:
            self.gpu_global_rank = 0
            self.gpu_world_size = 1

        # RND components
        if rnd_cfg:
            # Extract parameters used in ppo
            rnd_lr = rnd_cfg.pop("learning_rate", 1e-3)
            # Create RND module
            self.rnd = RandomNetworkDistillation(device=self.device, **rnd_cfg)
            # Create RND optimizer
            params = self.rnd.predictor.parameters()
            self.rnd_optimizer = optim.Adam(params, lr=rnd_lr)
        else:
            self.rnd = None
            self.rnd_optimizer = None

        # Symmetry components
        if symmetry_cfg is not None:
            # Check if symmetry is enabled
            use_symmetry = symmetry_cfg["use_data_augmentation"] or symmetry_cfg["use_mirror_loss"]
            # Print that we are not using symmetry
            if not use_symmetry:
                print("Symmetry not used for learning. We will use it for logging instead.")
            # If function is a string then resolve it to a function
            if isinstance(symmetry_cfg["data_augmentation_func"], str):
                symmetry_cfg["data_augmentation_func"] = string_to_callable(symmetry_cfg["data_augmentation_func"])
            # Check valid configuration
            if not callable(symmetry_cfg["data_augmentation_func"]):
                raise ValueError(
                    f"Symmetry configuration exists but the function is not callable: "
                    f"{symmetry_cfg['data_augmentation_func']}"
                )
            # Check if the policy is compatible with symmetry
            if isinstance(policy, ActorCriticRecurrent):
                raise ValueError("Symmetry augmentation is not supported for recurrent policies.")
            # Store symmetry configuration
            self.symmetry = symmetry_cfg
        else:
            self.symmetry = None

        # PPO components
        self.policy = policy
        self.policy.to(self.device)

        # Create the optimizer
        self.optimizer = optim.Adam(self.policy.parameters(), lr=learning_rate)

        # Add storage
        self.storage = storage
        self.transition = RolloutStorage.Transition()

        # PPO parameters
        self.clip_param = clip_param
        self.num_learning_epochs = num_learning_epochs
        self.num_mini_batches = num_mini_batches
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self.gamma = gamma
        self.lam = lam
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value_loss = use_clipped_value_loss
        self.desired_kl = desired_kl
        self.schedule = schedule
        self.learning_rate = learning_rate
        self.normalize_advantage_per_mini_batch = normalize_advantage_per_mini_batch
        self.reward_normalizer = None
        if normalize_rewards:
            normalizer_gamma = self.gamma if reward_norm_gamma is None else reward_norm_gamma
            self.reward_normalizer = DiscountedRewardStdNormalizer(
                num_envs=self.storage.num_envs,
                gamma=normalizer_gamma,
                eps=reward_norm_eps,
                use_ema=reward_norm_use_ema,
                ema_alpha=reward_norm_ema_alpha,
                clip=reward_norm_clip,
                device=self.device,
            )
        self.fresh_transition_updates = bool(fresh_transition_updates)
        self.transition_query_env: VecEnv | None = None
        if self.fresh_transition_updates:
            if self.policy.is_recurrent:
                raise ValueError("fresh_transition_updates is not supported for recurrent PPO policies.")
            if self.rnd is not None:
                raise ValueError("fresh_transition_updates is not supported with RND.")
            if self.symmetry is not None:
                raise ValueError("fresh_transition_updates is not supported with symmetry augmentation or mirror loss.")

    def act(self, obs: TensorDict) -> torch.Tensor:
        if self.policy.is_recurrent:
            self.transition.hidden_states = self.policy.get_hidden_states()
        # Compute the actions and values
        self.transition.actions = self.policy.act(obs).detach()
        self.transition.values = self.policy.evaluate(obs).detach()
        self.transition.actions_log_prob = self.policy.get_actions_log_prob(self.transition.actions).detach()
        action_dist_loc, action_dist_scale = self._policy_distribution_stats(self.policy)
        self.transition.action_mean = action_dist_loc.detach()
        self.transition.action_sigma = action_dist_scale.detach()
        # Record observations before env.step()
        self.transition.observations = obs
        return self.transition.actions

    def _policy_distribution_stats(self, policy) -> tuple[torch.Tensor, torch.Tensor]:
        if hasattr(policy, "action_dist_loc") and hasattr(policy, "action_dist_scale"):
            return policy.action_dist_loc, policy.action_dist_scale
        return policy.action_mean, policy.action_std

    def set_transition_query_env(self, env: VecEnv) -> None:
        if not self.fresh_transition_updates:
            return
        if not env.supports_transition_queries():
            raise ValueError(
                f"fresh_transition_updates requires an environment with transition query support, got {type(env)}."
            )
        self.transition_query_env = env

    def record_transition_query_state(self, query_state: object) -> None:
        if self.fresh_transition_updates:
            self.transition.transition_query_state = query_state

    def process_env_step(
        self, obs: TensorDict, rewards: torch.Tensor, dones: torch.Tensor, extras: dict[str, torch.Tensor]
    ) -> None:
        dones = dones.to(self.device).bool()
        bootstrap_boundaries = bootstrap_boundary_mask(dones, extras)

        # Update the normalizers
        self.policy.update_normalization(obs)
        if self.rnd:
            self.rnd.update_normalization(obs)

        # Record the rewards and dones
        self.transition.rewards = self._normalize_rewards(rewards, dones).clone()
        self.transition.dones = dones
        self.transition.truncations = bootstrap_boundaries
        self.transition.timeout_bootstrap_values = self._compute_timeout_bootstrap_values(
            bootstrap_boundaries,
            extras,
        )

        # Compute the intrinsic rewards and add to extrinsic rewards
        if self.rnd:
            # Compute the intrinsic rewards
            self.intrinsic_rewards = self.rnd.get_intrinsic_reward(obs)
            # Add intrinsic rewards to extrinsic rewards
            self.transition.rewards += self.intrinsic_rewards

        # Record the transition
        self.storage.add_transition(self.transition)
        self.transition.clear()
        self.policy.reset(dones)

    def _normalize_rewards(self, rewards: torch.Tensor, dones: torch.Tensor) -> torch.Tensor:
        rewards = rewards.to(self.device)
        if self.reward_normalizer is None:
            return rewards
        return self.reward_normalizer(rewards, dones)

    def train_mode(self) -> None:
        if self.reward_normalizer is not None:
            self.reward_normalizer.train()

    def eval_mode(self) -> None:
        if self.reward_normalizer is not None:
            self.reward_normalizer.eval()

    def reward_normalizer_state_dict(self) -> dict[str, torch.Tensor] | None:
        if self.reward_normalizer is None:
            return None
        return self.reward_normalizer.state_dict()

    def reward_normalizer_metrics(self) -> dict[str, float]:
        if self.reward_normalizer is None:
            return {}
        return self.reward_normalizer.metrics()

    def load_reward_normalizer_state_dict(self, state_dict: dict[str, torch.Tensor] | None) -> None:
        if self.reward_normalizer is not None and state_dict is not None:
            self.reward_normalizer.load_checkpoint_state_dict(state_dict)

    def compute_returns(self, obs: TensorDict) -> None:
        st = self.storage
        # Compute value for the last step
        last_values = self.policy.evaluate(obs).detach()
        # Compute returns and advantages
        advantage = 0
        for step in reversed(range(st.num_transitions_per_env)):
            # If we are at the last step, bootstrap the return value
            next_values = last_values if step == st.num_transitions_per_env - 1 else st.values[step + 1]
            time_outs = st.truncations[step].bool()
            true_terminals = st.dones[step].bool() & ~time_outs
            next_values = torch.where(time_outs, st.timeout_bootstrap_values[step], next_values)
            # 1 if the transition has a bootstrap target, 0 for true environment terminals
            has_bootstrap = 1.0 - true_terminals.float()
            # 1 if GAE may continue across the next stored rollout state
            continues_rollout = 1.0 - st.dones[step].float()
            # TD error: r_t + gamma * V(s_{t+1}) - V(s_t)
            delta = st.rewards[step] + has_bootstrap * self.gamma * next_values - st.values[step]
            # Advantage: A(s_t, a_t) = delta_t + gamma * lambda * A(s_{t+1}, a_{t+1})
            advantage = delta + continues_rollout * self.gamma * self.lam * advantage
            # Return: R_t = A(s_t, a_t) + V(s_t)
            st.returns[step] = advantage + st.values[step]
        # Compute the advantages
        st.advantages = st.returns - st.values
        # Normalize the advantages if per minibatch normalization is not used
        if not self.normalize_advantage_per_mini_batch:
            st.advantages = (st.advantages - st.advantages.mean()) / (st.advantages.std() + 1e-8)

    def _compute_timeout_bootstrap_values(
        self, time_outs: torch.Tensor, extras: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        timeout_bootstrap_values = torch.zeros_like(self.transition.values)
        if not torch.any(time_outs):
            return timeout_bootstrap_values

        terminal_obs = terminal_observations(time_outs, extras, self.device)
        hidden_states = clone_policy_hidden_states(self.policy)
        terminal_values = self.policy.evaluate(terminal_obs).detach().view_as(timeout_bootstrap_values)
        restore_policy_hidden_states(self.policy, hidden_states)
        timeout_bootstrap_values[time_outs.view(-1)] = terminal_values[time_outs.view(-1)]
        return timeout_bootstrap_values

    def _query_fresh_transition_batch(
        self,
        time_indices: torch.Tensor,
        env_indices: torch.Tensor,
        actions: torch.Tensor,
    ) -> TransitionQueryResult:
        if self.transition_query_env is None:
            raise RuntimeError("fresh_transition_updates is enabled but no transition query environment was set.")

        batch_size = int(actions.shape[0])
        observations_out: TensorDict | None = None
        terminal_observations_out: TensorDict | None = None
        rewards_out = actions.new_empty(batch_size)
        dones_out = torch.empty(batch_size, dtype=torch.bool, device=actions.device)
        time_outs_out = torch.empty(batch_size, dtype=torch.bool, device=actions.device)
        success_bootstraps_out = torch.empty(batch_size, dtype=torch.bool, device=actions.device)

        for step in torch.unique(time_indices, sorted=True):
            step_mask = time_indices == step
            positions = step_mask.nonzero(as_tuple=False).squeeze(-1)
            query_state = self.storage.transition_query_states[int(step.item())]
            if query_state is None:
                raise RuntimeError(f"Missing transition query state for rollout step {int(step.item())}.")

            result = self.transition_query_env.query_transitions(
                query_state,
                env_indices[positions],
                actions[positions].detach(),
            )
            result_obs = result.observations.to(self.device)
            result_rewards = result.rewards.to(device=actions.device, dtype=actions.dtype).view(-1)
            result_dones = result.dones.to(device=actions.device).bool().view(-1)
            result_time_outs = result.extras["time_outs"].to(device=actions.device).bool().view(-1)
            result_success_bootstraps = torch.as_tensor(
                result.extras.get("success_bootstraps", torch.zeros_like(result_dones)),
                device=actions.device,
                dtype=torch.bool,
            ).view(-1)

            if observations_out is None:
                observations_out = TensorDict(
                    {
                        key: value.new_empty((batch_size, *value.shape[1:]))
                        for key, value in result_obs.items()
                    },
                    batch_size=[batch_size],
                    device=self.device,
                )
            for key, value in result_obs.items():
                observations_out[key][positions] = value

            rewards_out[positions] = result_rewards
            dones_out[positions] = result_dones
            time_outs_out[positions] = result_time_outs
            success_bootstraps_out[positions] = result_success_bootstraps

            if "terminal_observations" in result.extras:
                result_terminal_obs = result.extras["terminal_observations"].to(self.device)
                if terminal_observations_out is None:
                    terminal_observations_out = TensorDict(
                        {
                            key: value.new_empty((batch_size, *value.shape[1:]))
                            for key, value in result_terminal_obs.items()
                        },
                        batch_size=[batch_size],
                        device=self.device,
                    )
                for key, value in result_terminal_obs.items():
                    terminal_observations_out[key][positions] = value

        if observations_out is None:
            raise RuntimeError("fresh_transition_updates received an empty minibatch.")

        extras: dict[str, torch.Tensor | TensorDict] = {
            "time_outs": time_outs_out,
            "success_bootstraps": success_bootstraps_out,
        }
        if terminal_observations_out is not None:
            extras["terminal_observations"] = terminal_observations_out
        return TransitionQueryResult(observations_out, rewards_out, dones_out, extras)

    def _fresh_value_loss(
        self,
        value_batch: torch.Tensor,
        fresh_returns: torch.Tensor,
        target_values_batch: torch.Tensor,
    ) -> torch.Tensor:
        if self.use_clipped_value_loss:
            value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(
                -self.clip_param, self.clip_param
            )
            value_losses = (value_batch - fresh_returns).pow(2)
            value_losses_clipped = (value_clipped - fresh_returns).pow(2)
            return torch.max(value_losses, value_losses_clipped).mean()
        return (fresh_returns - value_batch).pow(2).mean()

    def _fresh_query_next_bootstrap_values(self, query_result: TransitionQueryResult) -> torch.Tensor:
        return self.policy.evaluate(query_result.observations).detach()

    def _fresh_query_terminal_bootstrap_values(
        self,
        terminal_obs: TensorDict,
        reference_values: torch.Tensor,
    ) -> torch.Tensor:
        return self.policy.evaluate(terminal_obs).detach().view_as(reference_values)

    def _fresh_query_bootstrap_values(
        self,
        query_result: TransitionQueryResult,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bootstrap_values = self._fresh_query_next_bootstrap_values(query_result)
        dones = query_result.dones.to(self.device).bool().view_as(bootstrap_values)
        bootstrap_boundaries = bootstrap_boundary_mask(dones, query_result.extras)

        if torch.any(bootstrap_boundaries):
            terminal_obs = terminal_observations(
                bootstrap_boundaries,
                query_result.extras,
                self.device,
            )
            timeout_bootstrap_values = self._fresh_query_terminal_bootstrap_values(
                terminal_obs,
                bootstrap_values,
            )
            bootstrap_values = torch.where(
                bootstrap_boundaries,
                timeout_bootstrap_values,
                bootstrap_values,
            )

        true_terminals = dones & ~bootstrap_boundaries
        has_bootstrap = 1.0 - true_terminals.float()
        return bootstrap_values, has_bootstrap

    def _apply_adaptive_learning_rate(
        self,
        mu_batch: torch.Tensor,
        sigma_batch: torch.Tensor,
        old_mu_batch: torch.Tensor,
        old_sigma_batch: torch.Tensor,
        eps: float = 1.0e-8,
    ) -> None:
        if self.desired_kl is None or self.schedule != "adaptive":
            return
        with torch.inference_mode():
            kl = diagonal_gaussian_kl_from_stats(
                old_mu_batch,
                old_sigma_batch,
                mu_batch,
                sigma_batch,
                min_std=eps,
            )
            kl_mean = torch.mean(kl)

            if self.is_multi_gpu:
                torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                kl_mean /= self.gpu_world_size

            if self.gpu_global_rank == 0:
                if kl_mean > self.desired_kl * 2.0:
                    self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                    self.learning_rate = min(1e-2, self.learning_rate * 1.5)

            if self.is_multi_gpu:
                lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                torch.distributed.broadcast(lr_tensor, src=0)
                self.learning_rate = lr_tensor.item()

            for param_group in self.optimizer.param_groups:
                param_group["lr"] = self.learning_rate

    def _fresh_update(self) -> dict[str, float]:
        mean_value_loss = 0
        mean_actor_loss = 0
        mean_entropy = 0

        generator = self.storage.mini_batch_generator(
            self.num_mini_batches, self.num_learning_epochs, with_indices=True
        )
        for (
            obs_batch,
            _,
            target_values_batch,
            _,
            _,
            _,
            _,
            old_mu_batch,
            old_sigma_batch,
            _,
            _,
            time_indices_batch,
            env_indices_batch,
        ) in generator:
            fresh_actions = self.policy.act(obs_batch)
            fresh_log_prob = self.policy.get_actions_log_prob(fresh_actions).view(-1, 1)
            value_batch = self.policy.evaluate(obs_batch)
            mu_batch, sigma_batch = self._policy_distribution_stats(self.policy)
            entropy_batch = self.policy.entropy

            self._apply_adaptive_learning_rate(mu_batch, sigma_batch, old_mu_batch, old_sigma_batch)
            query_result = self._query_fresh_transition_batch(
                time_indices_batch,
                env_indices_batch,
                fresh_actions.detach(),
            )

            with torch.no_grad():
                bootstrap_values, has_bootstrap = self._fresh_query_bootstrap_values(query_result)
                fresh_rewards = query_result.rewards.to(
                    device=self.device,
                    dtype=bootstrap_values.dtype,
                ).view_as(bootstrap_values)
                fresh_returns = fresh_rewards + self.gamma * has_bootstrap * bootstrap_values
                fresh_advantages = (fresh_returns - value_batch.detach()).detach()
                if self.normalize_advantage_per_mini_batch:
                    fresh_advantages = (fresh_advantages - fresh_advantages.mean()) / (
                        fresh_advantages.std() + 1e-8
                    )

            actor_loss = -(fresh_log_prob * fresh_advantages).mean()
            value_loss = self._fresh_value_loss(value_batch, fresh_returns.detach(), target_values_batch)
            loss = actor_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy_batch.mean()

            self.optimizer.zero_grad()
            loss.backward()

            if self.is_multi_gpu:
                self.reduce_parameters()

            nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.optimizer.step()

            mean_value_loss += value_loss.item()
            mean_actor_loss += actor_loss.item()
            mean_entropy += entropy_batch.mean().item()

        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_actor_loss /= num_updates
        mean_entropy /= num_updates

        self.storage.clear()
        return {
            "value": mean_value_loss,
            "surrogate": mean_actor_loss,
            "entropy": mean_entropy,
        }

    def update(self) -> dict[str, float]:
        if self.fresh_transition_updates:
            return self._fresh_update()

        mean_value_loss = 0
        mean_surrogate_loss = 0
        mean_entropy = 0
        mean_kl = 0
        # RND loss
        mean_rnd_loss = 0 if self.rnd else None
        # Symmetry loss
        mean_symmetry_loss = 0 if self.symmetry else None

        # Get mini batch generator
        if self.policy.is_recurrent:
            generator = self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        # Iterate over batches
        for (
            obs_batch,
            actions_batch,
            target_values_batch,
            advantages_batch,
            returns_batch,
            _,
            old_actions_log_prob_batch,
            old_mu_batch,
            old_sigma_batch,
            hidden_states_batch,
            masks_batch,
        ) in generator:
            num_aug = 1  # Number of augmentations per sample. Starts at 1 for no augmentation.
            original_batch_size = obs_batch.batch_size[0]

            # Check if we should normalize advantages per mini batch
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    advantages_batch = (advantages_batch - advantages_batch.mean()) / (advantages_batch.std() + 1e-8)

            # Perform symmetric augmentation
            if self.symmetry and self.symmetry["use_data_augmentation"]:
                # Augmentation using symmetry
                data_augmentation_func = self.symmetry["data_augmentation_func"]
                # Returned shape: [batch_size * num_aug, ...]
                obs_batch, actions_batch = data_augmentation_func(
                    obs=obs_batch,
                    actions=actions_batch,
                    env=self.symmetry["_env"],
                )
                # Compute number of augmentations per sample
                num_aug = int(obs_batch.batch_size[0] / original_batch_size)
                # Repeat the rest of the batch
                old_actions_log_prob_batch = old_actions_log_prob_batch.repeat(num_aug, 1)
                target_values_batch = target_values_batch.repeat(num_aug, 1)
                advantages_batch = advantages_batch.repeat(num_aug, 1)
                returns_batch = returns_batch.repeat(num_aug, 1)

            # Recompute actions log prob and entropy for current batch of transitions
            # Note: We need to do this because we updated the policy with the new parameters
            self.policy.act(obs_batch, masks=masks_batch, hidden_state=hidden_states_batch[0])
            actions_log_prob_batch = self.policy.get_actions_log_prob(actions_batch)
            value_batch = self.policy.evaluate(obs_batch, masks=masks_batch, hidden_state=hidden_states_batch[1])
            # Note: We only keep the entropy of the first augmentation (the original one)
            mu_batch, sigma_batch = self._policy_distribution_stats(self.policy)
            mu_batch = mu_batch[:original_batch_size]
            sigma_batch = sigma_batch[:original_batch_size]
            entropy_batch = self.policy.entropy[:original_batch_size]

            # Compute KL divergence and adapt the learning rate
            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl = diagonal_gaussian_kl_from_stats(
                        old_mu_batch,
                        old_sigma_batch,
                        mu_batch,
                        sigma_batch,
                    )
                    kl_mean = torch.mean(kl)

                    # Reduce the KL divergence across all GPUs
                    if self.is_multi_gpu:
                        torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                        kl_mean /= self.gpu_world_size

                    # Update the learning rate only on the main process
                    # TODO: Is this needed? If KL-divergence is the "same" across all GPUs,
                    #       then the learning rate should be the same across all GPUs.
                    if self.gpu_global_rank == 0:
                        if kl_mean > self.desired_kl * 2.0:
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)

                    # Update the learning rate for all GPUs
                    if self.is_multi_gpu:
                        lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                        torch.distributed.broadcast(lr_tensor, src=0)
                        self.learning_rate = lr_tensor.item()

                    # Update the learning rate for all parameter groups
                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = self.learning_rate
                    mean_kl += kl_mean.item()

            # Surrogate loss
            ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
            surrogate = -torch.squeeze(advantages_batch) * ratio
            surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            # Value function loss
            if self.use_clipped_value_loss:
                value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(
                    -self.clip_param, self.clip_param
                )
                value_losses = (value_batch - returns_batch).pow(2)
                value_losses_clipped = (value_clipped - returns_batch).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (returns_batch - value_batch).pow(2).mean()

            loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy_batch.mean()

            # Symmetry loss
            if self.symmetry:
                # Obtain the symmetric actions
                # Note: If we did augmentation before then we don't need to augment again
                if not self.symmetry["use_data_augmentation"]:
                    data_augmentation_func = self.symmetry["data_augmentation_func"]
                    obs_batch, _ = data_augmentation_func(obs=obs_batch, actions=None, env=self.symmetry["_env"])
                    # Compute number of augmentations per sample
                    num_aug = int(obs_batch.shape[0] / original_batch_size)

                # Actions predicted by the actor for symmetrically-augmented observations
                mean_actions_batch = self.policy.act_inference(obs_batch.detach().clone())

                # Compute the symmetrically augmented actions
                # Note: We are assuming the first augmentation is the original one. We do not use the action_batch from
                # earlier since that action was sampled from the distribution. However, the symmetry loss is computed
                # using the mean of the distribution.
                action_mean_orig = mean_actions_batch[:original_batch_size]
                _, actions_mean_symm_batch = data_augmentation_func(
                    obs=None, actions=action_mean_orig, env=self.symmetry["_env"]
                )

                # Compute the loss
                mse_loss = torch.nn.MSELoss()
                symmetry_loss = mse_loss(
                    mean_actions_batch[original_batch_size:], actions_mean_symm_batch.detach()[original_batch_size:]
                )
                # Add the loss to the total loss
                if self.symmetry["use_mirror_loss"]:
                    loss += self.symmetry["mirror_loss_coeff"] * symmetry_loss
                else:
                    symmetry_loss = symmetry_loss.detach()

            # RND loss
            # TODO: Move this processing to inside RND module.
            if self.rnd:
                # Extract the rnd_state
                # TODO: Check if we still need torch no grad. It is just an affine transformation.
                with torch.no_grad():
                    rnd_state_batch = self.rnd.get_rnd_state(obs_batch[:original_batch_size])
                    rnd_state_batch = self.rnd.state_normalizer(rnd_state_batch)
                # Predict the embedding and the target
                predicted_embedding = self.rnd.predictor(rnd_state_batch)
                target_embedding = self.rnd.target(rnd_state_batch).detach()
                # Compute the loss as the mean squared error
                mseloss = torch.nn.MSELoss()
                rnd_loss = mseloss(predicted_embedding, target_embedding)

            # Compute the gradients for PPO
            self.optimizer.zero_grad()
            loss.backward()
            # Compute the gradients for RND
            if self.rnd:
                self.rnd_optimizer.zero_grad()
                rnd_loss.backward()

            # Collect gradients from all GPUs
            if self.is_multi_gpu:
                self.reduce_parameters()

            # Apply the gradients for PPO
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.optimizer.step()
            # Apply the gradients for RND
            if self.rnd_optimizer:
                self.rnd_optimizer.step()

            # Store the losses
            mean_value_loss += value_loss.item()
            mean_surrogate_loss += surrogate_loss.item()
            mean_entropy += entropy_batch.mean().item()
            # RND loss
            if mean_rnd_loss is not None:
                mean_rnd_loss += rnd_loss.item()
            # Symmetry loss
            if mean_symmetry_loss is not None:
                mean_symmetry_loss += symmetry_loss.item()

        # Divide the losses by the number of updates
        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_entropy /= num_updates
        mean_kl /= num_updates
        if mean_rnd_loss is not None:
            mean_rnd_loss /= num_updates
        if mean_symmetry_loss is not None:
            mean_symmetry_loss /= num_updates

        # Clear the storage
        self.storage.clear()

        # Construct the loss dictionary
        loss_dict = {
            "value": mean_value_loss,
            "surrogate": mean_surrogate_loss,
            "entropy": mean_entropy,
        }
        if self.desired_kl is not None and self.schedule == "adaptive":
            loss_dict["Policy/kl_divergence"] = mean_kl
        if self.rnd:
            loss_dict["rnd"] = mean_rnd_loss
        if self.symmetry:
            loss_dict["symmetry"] = mean_symmetry_loss

        return loss_dict

    def broadcast_parameters(self) -> None:
        """Broadcast model parameters to all GPUs."""
        # Obtain the model parameters on current GPU
        model_params = [self.policy.state_dict()]
        if self.rnd:
            model_params.append(self.rnd.predictor.state_dict())
        # Broadcast the model parameters
        torch.distributed.broadcast_object_list(model_params, src=0)
        # Load the model parameters on all GPUs from source GPU
        self.policy.load_state_dict(model_params[0])
        if self.rnd:
            self.rnd.predictor.load_state_dict(model_params[1])

    def reduce_parameters(self) -> None:
        """Collect gradients from all GPUs and average them.

        This function is called after the backward pass to synchronize the gradients across all GPUs.
        """
        # Create a tensor to store the gradients
        grads = [param.grad.view(-1) for param in self.policy.parameters() if param.grad is not None]
        if self.rnd:
            grads += [param.grad.view(-1) for param in self.rnd.parameters() if param.grad is not None]
        all_grads = torch.cat(grads)

        # Average the gradients across all GPUs
        torch.distributed.all_reduce(all_grads, op=torch.distributed.ReduceOp.SUM)
        all_grads /= self.gpu_world_size

        # Get all parameters
        all_params = self.policy.parameters()
        if self.rnd:
            all_params = chain(all_params, self.rnd.parameters())

        # Update the gradients for all parameters with the reduced gradients
        offset = 0
        for param in all_params:
            if param.grad is not None:
                numel = param.numel()
                # Copy data back from shared buffer
                param.grad.data.copy_(all_grads[offset : offset + numel].view_as(param.grad.data))
                # Update the offset for the next parameter
                offset += numel
