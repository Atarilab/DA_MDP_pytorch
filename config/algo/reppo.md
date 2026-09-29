# REPPO

REPPO extends PPO with a learned energy-style actor target built from a critic
over actions. It uses an `ActorQ` policy, where the critic estimates action
values and the actor is updated with sampled actions from the policy.

## Objective Shape

The critic learns a return target, while the actor is regularized toward a
maximum-entropy target distribution derived from

```math
\exp(Q(s,a) / \alpha_\tau).
```

The entropy temperature is learned with a target-entropy dual update:

```math
L_\tau =
\alpha_\tau \operatorname{stopgrad}(H(\pi_\theta)-H_{target}).
```

## Actor And Critic Updates

The implementation can interleave actor and critic updates. The actor samples
candidate actions, evaluates their critic values, and forms normalized weights
for the policy update. The critic can use either MSE targets or the
histogram-loss Gaussian value representation when configured.

## Config Fields

- `target_entropy`: Per-action entropy target.
- `critic_loss_type`: `mse` or `hl_gauss`.
- `use_tanh_entropy`, `tanh_entropy_num_samples`: Entropy estimation for tanh
  action distributions.
- `interleave_actor_critic_updates`: Alternates actor and critic updates inside
  one learning pass.
- `auto_value_range_tuning`: Adapts the critic value support for histogram
  critics.
- `update_entropy_lagrangian`: Enables the learned entropy temperature update.
