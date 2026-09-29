# DMERLMaxEntWPO

`DMERLMaxEntWPO` is an additive port of the maximum-entropy WPO actor loss in
DMERL. It shares REPPO's rollout, soft-return, and critic updates, but is a
different algorithm from this repository's existing `MaxEntWPO`.

For a detached current-policy action, it computes the action score and critic
gradient and minimizes the score surrogate from Eq. 4 of the DA-MDP paper:

```math
L_{WPO} = E\left[
\operatorname{stopgrad}\left(
\alpha_T \nabla_a \log \pi_\theta(a|s)-\nabla_a Q(s,a)
\right)^T
\nabla_a \log \pi_\theta(a|s)
\right].
```

The action is detached before differentiating the score, while the score keeps
its mixed action/parameter derivative so it can update the actor. Critic
parameters are frozen during the actor step. For `TanhNormal`, the sampler
retains the pre-tanh latent and computes both its log probability and analytical
action score from that same value. This avoids the inconsistent
`atanh(tanh(z))` round trip when float32 `tanh` rounds to exactly `-1` or `1`.
Samples are clipped in latent space to `action_clip_value` inside the configured
action interval before the score and critic gradients are evaluated. Set
`num_wpo_action_samples` to average the score surrogate over several
current-policy actions per state. This reduces Monte Carlo variance at a
roughly proportional critic-evaluation cost; it is independent of
`kl_num_samples`.

## Fisher approximation

By default, `disable_wpo_fisher_preconditioning: false` enables the Gaussian
approximation used by DMERL: mean gradients are scaled by the detached policy
variance, and `log_std` gradients are multiplied by one half. This changes
gradients without changing forward policy values. Set the flag to `true` to
use the raw actor parameterization. `log_std_min` and `log_std_max` continue to
bound the state-dependent Gaussian standard deviation. With
`smooth_log_std_min: true`, the hard lower clamp is replaced by
`log_std_min + softplus(raw_log_std - log_std_min)`. This preserves the
gradient `sigmoid(raw_log_std - log_std_min)` below the floor, while an inverse
transform at initialization keeps the effective standard deviation equal to
`init_noise_std`. The flag defaults to false and the upper clamp remains exact.
With `smooth_log_std_bounds: true`, both hard clamps are instead replaced by

```math
\log\sigma = \ell
+ \operatorname{softplus}(x-\ell)
- \operatorname{softplus}(x-u),
```

where `x` is the raw network output and `(ell, u)` are `log_std_min` and
`log_std_max`. This map approaches both bounds smoothly, is nearly the
identity away from them, and is mutually exclusive with `smooth_log_std_min`.

## Trust region and dual variables

The trust region is separate from the score residual. The default `analytic`
estimator uses the exact underlying diagonal-Gaussian forward
`KL(old || current)`; a shared tanh and affine transform preserves that KL.
The sampled `k1` and nonnegative control-variate `k3` alternatives draw
`kl_num_samples: 16` actions. `reverse_kl: true` reverses the distributions.

With `actor_kl_clip_mode: clipped`, states below `kl_bound` use the WPO loss and
states at or above the bound use the detached-multiplier KL loss. With `full`,
the KL loss is added to WPO everywhere. `reduce_kl: false` removes the KL term
from the actor loss while retaining the diagnostic and optional dual update.

The dedicated MuJoCo config uses analytic forward KL, clipped KL mode, eight WPO
actions per state, 1,024 environments, and a `[512, 512, 256]` critic. The
positive dual variables are stored as log parameters in `ActorQ`:

```math
L_T = \alpha_T\operatorname{stopgrad}(H(\pi)-H_{target}),
```

```math
L_{KL} = -\alpha_{KL}\operatorname{stopgrad}(KL-KL_{bound}).
```

`update_entropy_lagrangian` and `update_kl_lagrangian` independently enable
these updates. The example configuration starts both multipliers at `0.01`,
uses a KL bound of `0.05`, and disables reward normalization.

With `use_pfau_kl_regularization: true`, the clipped/full trust-region branch
and learned KL multiplier are replaced by the fixed soft regularizer from the
WPO Control Suite experiments:

```math
L = L_{WPO} + \alpha_\mu D_\mu + \alpha_\Sigma D_\Sigma,
```

```math
D_\mu = \frac12\sum_i
\frac{(\mu_{\theta,i}-\mu_{old,i})^2}{\sigma_{old,i}^2},
\qquad
D_\Sigma = \sum_i\left[
\log\frac{\sigma_{\theta,i}}{\sigma_{old,i}}
+ \frac{\sigma_{old,i}^2}{2\sigma_{\theta,i}^2}
- \frac12
\right].
```

This is the Song et al. decoupling cited by WPO: `D_mu` cannot update the
current scale and `D_Sigma` cannot update the current mean. Their gradients
also bypass WPO Fisher preconditioning, while `L_WPO` remains preconditioned.
The coefficient defaults match Pfau et al., `alpha_mu = log(2)` and
`alpha_Sigma = 10000`. The entropy-temperature dual remains active. The
example policy log-standard-deviation bounds now default to `[-5, 2]`.

This algorithm intentionally does not expose MaxEntWPO's target-SNIS, target
ESS, or momentum configuration fields.
