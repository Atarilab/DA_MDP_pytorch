# DA:RePPO

`DAMDPREPPO` applies REPPO's pathwise maximum-entropy update to one
transition of the diffusion-augmented MDP at a time. For a current
reparameterized sample

```math
y=\mu_\theta^q(z)+\sigma_\theta^q(z)\odot\xi,
\qquad \xi\sim\mathcal N(0,I),
```

the unconstrained actor objective is

```math
L_{\mathrm{ME}}(\theta,\phi;z)
=
\mathbb E_\xi
\left[
\alpha\left(
\log q_\theta(y\mid z)
-\log p_\phi(x\mid y,s,i+1)
\right)
-Q_{\bar\psi}(z,y)
\right].
```

`Q_{\bar\psi}` is frozen during the actor update, while gradients flow through
the sampled `y`, the reverse kernel, and every enabled destination-kernel
parameter. DA-MDP reward normalization is rejected until the critic,
Q-gradient guidance, optimizer state, and temperature can be rescaled
consistently; released presets therefore use raw reward units.

The default trust region uses the exact forward conditional KL and its chain
sum:

```math
\widehat D_{\mathrm{chain}}
=\mathbb E_{\mathrm{old\,path}}
\sum_iD_{\mathrm{KL}}
\left(q_{\mathrm{old}}(\cdot\mid z_i)
\middle\|q_\theta(\cdot\mid z_i)\right).
```

The clipped REPPO update is

```math
L_{\mathrm{actor}}
=
\begin{cases}
L_{\mathrm{ME}},&
\widehat D_{\mathrm{chain}}\le\epsilon_{\mathrm{KL}},\\
\alpha_{\mathrm{KL}}\widehat D_{\mathrm{chain}},&
\widehat D_{\mathrm{chain}}>\epsilon_{\mathrm{KL}}.
\end{cases}
```

This is `actor_kl_clip_mode: clipped`. The implementation also exposes `full`
(always add the configured KL penalty) and `value` (primary objective only),
as defined in the [common algorithm notes](README.md#consecutive-policy-kl).
`kl_estimator: analytic` uses the closed-form diagonal-Gaussian KL. Setting
`kl_estimator: sampled` instead uses `kl_num_samples` reparameterized samples;
the legacy REPPO comparison is `kl_num_samples: 4`. For the default forward
direction this estimates

```math
\widehat D_{\mathrm{KL}}
=\frac{1}{M}\sum_{m=1}^M
\left[\log q_{\mathrm{old}}(y_m\mid z)
-\log q_\theta(y_m\mid z)\right],
\qquad y_m\sim q_{\mathrm{old}}.
```

`consecutive_kl_direction: reverse` swaps source and target for either
estimator. The sampled estimate is unbiased but can be negative for a finite
sample count; the analytic estimator therefore remains the default.

### Interpretation of `kl_bound` and JAX DMERL parity

For a diagonal Gaussian reverse kernel, the PyTorch one-step statistic is

```math
D_i^{(C)}
=
\frac12\sum_{j=1}^{Cd}
\left[
2\log\frac{\sigma_{\theta,ij}}{\sigma_{\mathrm{old},ij}}
+\frac{\sigma_{\mathrm{old},ij}^2
+(\mu_{\mathrm{old},ij}-\mu_{\theta,ij})^2}
{\sigma_{\theta,ij}^2}
-1
\right],
```

where `d` is the environment-action dimension and `C=action_chunk_size`.
With `kl_scope: chain`, a sampled diffusion row is gated and dual-controlled
using `K D_i^(C)`, where `K=diffusion_steps`. Averaging uniformly over rows
makes this an unbiased estimator of the mean sum of local conditional KLs,
but the per-row clipped gate is still based on the `K`-scaled local value.

When `scale_kl_bound_by_action_chunk_size: true`, the configured bound is
interpreted per environment action:

```math
\epsilon_{\mathrm{effective}}=C\epsilon_{\mathrm{configured}}.
```

Thus the HopperHop chunk-4 preset with `K=8`, `d=4`, and
`kl_bound: 0.04` applies

```math
8D_i^{(4)}\le 4(0.04)=0.16,
```

where `D_i^(4)` is a 16-dimensional chunk-kernel KL. The local JAX DMERL
DA:RePPO implementation uses `reverse_kl: false` and instead applies

```math
8\widehat D_i^{(1)}<0.04,
\qquad
\widehat D_i^{(1)}
=\frac1{16}\sum_{m=1}^{16}
\left[
\log q_{\mathrm{old}}(y_m\mid z_i)
-\log q_\theta(y_m\mid z_i)
\right],
\quad y_m\sim q_{\mathrm{old}},
```

to one four-dimensional environment action. Consequently, `0.04` has the
same *nominal per-environment-action budget* in the two configurations only
under the additive/comparable-chunk assumption. It is not the same literal
joint-policy constraint: the PyTorch effective threshold is `0.16` for the
16-dimensional action chunk. PyTorch also uses an exact analytic conditional
KL, whereas JAX uses a 16-sample Monte Carlo estimate. Their expectations
agree for identical Gaussian kernels, but finite-sample noise can make JAX's
clipped decisions differ. Both actor gates extrapolate one local conditional
KL by `K`; neither gate evaluates all `K` conditionals of a newly sampled
chain. One additional JAX caveat is dormant in the compared preset:
`logratio_one_step` accepts `target_obs` but evaluates the target kernel with
`obs`. Since that preset has `langevin_param: false`, both values are the same;
if JAX Q-gradient conditioning is enabled, the unused target observation would
become a real conditioning mismatch rather than a KL-bound normalization
difference.

The actor sample is drawn from a fresh reverse-kernel evaluation by default,
separately from the evaluation used by the consecutive-policy KL. An opt-in
runtime optimization can reuse the latter kernel parameters:

```yaml
algorithm:
  reuse_current_reverse_kernel_evaluation: true
```

The flag defaults to `false`. It removes one reverse-control and Q-gradient
evaluation per actor minibatch, but should be enabled only when deliberately
testing that shared-evaluation convention.

An additional, independent analytic trust region can constrain
`p_phi(. | y_i, s, i+1)` against its rollout snapshot; see the
[forward-kernel trust-region settings](README.md#forward-kernel-trust-region).
When both constraints use `clipped`, the reverse and forward computational
paths are gated separately.  A violated forward bound replaces only the
forward contribution of `L_ME` with its own KL gradient.

## Q-gradient drift parameterization

New configurations select exactly one of three guidance modes:

```yaml
algorithm:
  guidance_mode: none                    # no Q-gradient guidance
  # guidance_mode: prior_to_target       # prior score -> terminal-Q score
  # guidance_mode: local_forward_current_q # forward-kernel score + current Q
```

`prior_to_target` uses the fixed cosine interpolation by default. The older
boolean controls remain accepted only for reproducing archived runs and must
not be combined with `guidance_mode`.

DA:RePPO's guided modes use the drift-and-gradient clipping parameterization from
[Denoising Diffusion Samplers, Appendix D.4.3](https://arxiv.org/abs/2302.13834)
by default. The target-density score in that parameterization is replaced by
the requested action gradient of the current Q critic:

```math
u_\theta(s,x,k)
=\operatorname{clip}\left(
\operatorname{NN}_1(s,x,k;\theta)
+\operatorname{NN}_2(k;\theta)\odot
\operatorname{clip}(\nabla_x Q(s,x,k),-c_Q,c_Q),
-c_u,c_u
\right).
```

The defaults reproduce the paper's clipping magnitudes,
`q_gradient_clip: 100` and `drift_output_clip: 10000`. `NN_2` is a learned
time-conditioned, action-wise scale whose last layer is initialized to zero;
therefore enabling the feature does not change the initial policy. The Q
gradient is detached before it is supplied as an actor feature. Actor updates
learn `NN_1` and `NN_2` without updating the critic or differentiating through
Q Hessians. The critic is `Q(s,k,y)` and always omits the current latent. The
guidance evaluates this critic at `y=x` and differentiates with respect to
`y`. Select `guidance_mode: none` for the plain-drift parameterization.

The local forward/current-Q feature is selected with

```yaml
algorithm:
  guidance_mode: local_forward_current_q
```

For the REPPO objective, the locally optimal conditional at augmented state
`z_i=(s,x_i,i)` is

```math
q_i^*(y\mid z_i)
\propto
p_\phi(x_i\mid y,s,i+1)
\exp\!\left(Q_i(z_i,y)/\alpha\right).
```

The exact action-space target score, evaluated at `y=x_i`, is

```math
g_i
=
\left.
\left[
\nabla_y\log p_\phi(x_i\mid y,s,i+1)
+\frac{1}{\alpha}\nabla_yQ_i(z_i,y)
\right]
\right|_{y=x_i}.
```

To avoid the unstable division when the learned temperature becomes small,
the flag supplies the temperature-rescaled target score to the drift network:

```math
\widetilde g_i
=\operatorname{sg}(\alpha g_i)
=
\operatorname{sg}\!\left(
\left.
\left[
\alpha\nabla_y\log p_\phi(x_i\mid y,s,i+1)
+\nabla_yQ_i(z_i,y)
\right]
\right|_{y=x_i}
\right).
```

For positive scalar `alpha`, this preserves the exact target-score direction
before clipping. It is evaluated directly in the rescaled form, so no
intermediate `grad Q / alpha` can overflow. Both component gradients, the
temperature, and the combined feature are detached before entering the actor.
The existing inner elementwise clip is applied to `tilde g_i`, and the same
learned `NN_2(i)` scale and outer drift clip are retained. This changes only
the drift parameterization: `-log p` remains in the REPPO actor objective.

The prior-to-terminal-Q feature is selected for Gaussian
DMERL-Langevin policies:

```yaml
algorithm:
  guidance_mode: prior_to_target
  q_gradient_clip: 100.0
  drift_output_clip: 10000.0
```

Define the terminal action target and a geometric bridge by

```math
\pi_Q(a\mid s)\propto\exp(Q_{K-1}(s,a)/\alpha),
\qquad
\pi_{\lambda_i}(x\mid s)
\propto
\nu(x\mid s)^{1-\lambda_i}
\exp(\lambda_i Q_{K-1}(s,x)/\alpha).
```

Its score is

```math
\nabla_x\log\pi_{\lambda_i}
=(1-\lambda_i)\nabla_x\log\nu
+\lambda_i\nabla_xQ_{K-1}/\alpha.
```

The implementation supplies the numerically safer, direction-equivalent
temperature-rescaled feature

```math
\widetilde g_i
=\operatorname{sg}(\alpha)(1-\lambda_i)
\operatorname{sg}(\nabla_x\log\nu(x_i\mid s))
+\lambda_i\operatorname{sg}(\nabla_xQ_{K-1}(s,x_i))
```

to the same Appendix-D.4.3 `NN_2` branch. The prior score, terminal-Q action
gradient, and temperature are stop-gradient features; the optional schedule
is the only part of this feature that receives actor gradients. The Q query
always uses critic index `K-1`, but evaluates its action derivative at the
current latent `x_i`. The ordinary critic remains `Q(s,k,y)` and still omits
the current latent as a separate input.

The fixed linear schedule is `lambda_i=i/(K-1)`. The fixed cosine schedule is

```math
\lambda_i=\sin^2\!\left(\frac{\pi i}{2(K-1)}\right).
```

For `learn_langevin_guidance_schedule: true`, positive increments are
parameterized with `softplus`, cumulatively summed, and normalized. This
guarantees `lambda_0=0`, `lambda_{K-1}=1`, and monotonicity, while initializing
the learned schedule to the selected fixed schedule. The mode is mutually
exclusive with `use_target_score_guidance`.

This is a feature preconditioner: the standard DMERL kernel still adds its
fixed prior drift outside `NN_1 + NN_2 * tilde_g`. It therefore leaves the
kernel covariance and analytic KL formulas unchanged. DA:RePPO enables
the Q-only feature by default; this bridge remains opt-in. DA-MDP:WPO can use
the same flags but keeps all Q-gradient drift disabled by default. DA-PPO has
no Q critic and cannot use a terminal-Q feature.

The diffusion entropy lower bound is estimated by

```math
\widehat H_{\mathrm{lower}}
=-K\,\mathbb E[\ell_{\theta,\phi}],
```

and is used for the temperature dual:

```math
L_\alpha
=\alpha\,
\operatorname{sg}\left(
\widehat H_{\mathrm{lower}}-H_{\mathrm{target}}
\right).
```

`target_entropy_factor` is a signed per-policy-coordinate factor and defaults
to `-8` when configured as `null`, giving the path target `-8 d_a C` for
action-chunk length `C`. A positive DMERL multiplier `c` maps to a configured
factor `-c`, not to `+c`. The legacy `target_entropy` field is an absolute
path target. The complete
lower bound uses the run prior. Its resolved target instead uses
`target_entropy_prior_std: 3.0` by default so that changing the run's
`prior_std` does not change the numerical target.

By default the positive temperature and KL multipliers use their exact
exponentially parameterized Lagrangians. Setting

```yaml
algorithm:
  use_log_dual_loss: true
```

switches both enabled duals to non-vanishing log-coordinate objectives:

```math
L_\rho
=\rho\,\operatorname{sg}(\widehat H_{\mathrm{lower}}-H_{\mathrm{target}}),
\qquad \alpha=\exp(\rho),
```

```math
L_\xi
=\xi\,\operatorname{sg}(\epsilon_{\mathrm{KL}}-\widehat D_{\mathrm{chain}}),
\qquad \alpha_{\mathrm{KL}}=\exp(\xi).
```

The actor continues to use the positive exponentiated multipliers. Both log
parameters remain in their independent learning-rate groups in the shared
Adam optimizer. The flag changes the dual gradients only; it does not enable
a disabled entropy or KL constraint.

Temperature-update projection is independent of both the entropy estimator
and KL clipping. It is disabled by default. When enabled,

```yaml
algorithm:
  clip_temperature_updates: true
  max_log_temperature_update: 0.1
```

the optimizer first updates `rho=log(alpha)` normally and then projects it
against the frozen rollout-policy value `rho_rollout`:

```math
\rho\leftarrow
\operatorname{clip}(\rho,
\rho_{\mathrm{rollout}}-\Delta_\rho,
\rho_{\mathrm{rollout}}+\Delta_\rho),
\qquad \Delta_\rho=0.1.
```

Thus the default configured radius, if enabled, permits an alpha ratio in
`[exp(-0.1), exp(0.1)]`, approximately `[0.905, 1.105]`, over the complete
optimization phase for one rollout. The projection runs under `no_grad` after
each optimizer step; it does not erase Adam moments. Independently, alpha is
floored at `policy.min_alpha_temp` (default `1e-20`).

The Q critic is trained with TD(lambda) on augmented soft rewards:

```math
\delta_i^Q
=r_i^{soft}
+\gamma_i(1-\mathrm{terminated}_i)
Q_{\bar\psi}(z_{i+1},y_{i+1})
-Q_\psi(z_i,y_i),
```

```math
A_i^Q
=\delta_i^Q+
\gamma_i\lambda_i(1-\mathrm{boundary}_i)A_{i+1}^Q,
\qquad
y_i^Q=Q_\psi(z_i,y_i)+A_i^Q.
```

For every minibatch the Q critic is optimized first. The actor then uses that
fresh Q estimate with all critic parameters frozen. Scalar MSE, clipped scalar
MSE, and HL-Gauss critic regression are supported. The corrected frozen-target
auxiliary heads described for [DA-PPO](ppo.md#corrected-critic-auxiliaries)
are also available to this Q critic.
