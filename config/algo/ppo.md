# PPO

PPO optimizes a clipped policy-gradient surrogate using rollout actions sampled
from the policy that collected the batch.

```math
\rho_t(\theta) =
\exp(\log \pi_\theta(a_t | s_t) - \log \pi_{old}(a_t | s_t))
```

```math
L_{clip} =
-E_t\left[
\min\left(
\rho_t \hat A_t,
\operatorname{clip}(\rho_t, 1-\epsilon, 1+\epsilon)\hat A_t
\right)
\right].
```

The critic is trained toward GAE returns. Timeout transitions bootstrap from the
terminal observation when the environment provides it.

## Objective Terms

```math
L =
L_{clip}
+ c_v L_V
- c_H H(\pi_\theta).
```

`entropy_coef` controls the fixed entropy bonus. `desired_kl` and
`schedule: adaptive` optionally adjust the optimizer learning rate based on the
analytic Gaussian KL between the current and rollout policies.

## Fresh Transition Updates

When `fresh_transition_updates: true`, PPO samples new actions from the current
policy during the inner update and queries a supported environment for one-step
results:

```math
a \sim \pi_\theta(\cdot | s),
\qquad
(r,s',d)=Q_{env}(s,a).
```

The actor then uses

```math
L^{fresh}_{actor}
= -E[\log \pi_\theta(a|s)\operatorname{stopgrad}(\hat A^{fresh})]
- c_H H(\pi_\theta),
```

with

```math
\hat A^{fresh}
= r+\gamma(1-d)V_\theta(s')-V_\theta(s).
```

Fresh mode does not use importance ratios or PPO clipping. It is opt-in and
requires an environment implementing transition queries.

## Config Fields

- `clip_param`: PPO clipping radius.
- `value_loss_coef`: Critic loss coefficient.
- `entropy_coef`: Fixed entropy bonus coefficient (default: `0.005`).
- `desired_kl`: Target KL for adaptive learning-rate scheduling.
- `gamma`, `lam`: Discount and GAE lambda.
- `fresh_transition_updates`: Enables current-policy action resampling with
  non-mutating environment transition queries.
