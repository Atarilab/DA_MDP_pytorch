# Diffusion-Augmented Algorithms

This directory documents the diffusion-augmented algorithms implemented in
`rsl_rl`. The common augmented state is

```math
z_{t,i}=(s_t,x_{t,i},i),\qquad i=0,\ldots,K-1,
```

and the action in this augmented MDP is the next diffusion latent
`y_{t,i}=x_{t,i+1}`. Only the final diffusion transition executes an
environment action,

```math
a_t=f(x_{t,K}).
```

Every Gaussian DA-MDP policy requires one of the smooth bounded transforms
`tanh_clip`, `erf`, or `smooth_box`; raw terminal latents cannot be sent to the
environment. Q critics receive `f(y_i)` as their denoise-action input. The
optional target-potential correction is selected independently:

```yaml
algorithm:
  include_action_transform_jacobian: false  # default: latent target measure
  temperature_action_jacobian_estimator: disabled
```

For policies with `dmerl_architecture: true`, actor LayerNorm is enabled by
default after every hidden linear layer. It is applied independently to each
sample and does not mix environments or diffusion samples. Residual actor
connections remain separately opt-in. The generic DA-MDP actor already uses
LayerNorm through the shared `MLP`, so this closes the normalization gap for
the D-MERL actor:

```yaml
policy:
  dmerl_architecture: true
  # These are the effective defaults:
  dmerl_actor_layer_norm: true
  dmerl_actor_residual: false
```

Configs used to load D-MERL checkpoints created before actor LayerNorm became
the default must set `dmerl_actor_layer_norm: false`; otherwise the constructed
actor architecture will not match the checkpoint. Non-D-MERL diffusion actors
are unchanged.

When enabled, `final_action_clip` must be `1.0` so that the smooth map is not
followed by a non-invertible hard clip. The actor and soft-Q target then use

```math
\ell_f(z_i,y_i)
=\log q_\theta(y_i\mid z_i)
-\log p_\phi(x_i\mid y_i,s,i+1)
-\mathbf 1_{\{i=K-1\}}\log|\det J_f(y_i)|.
```

The temperature dual remains defined over the pre-transformed latent
diffusion path when `temperature_action_jacobian_estimator: disabled`. Two
opt-in estimators instead add a stop-gradient, current-policy terminal
Jacobian to the entropy lower bound during every minibatch update:

```yaml
algorithm:
  temperature_action_jacobian_estimator: fresh_terminal_sample
  # or, for final_action_transform: erf only:
  # temperature_action_jacobian_estimator: fresh_terminal_erf_gaussian
```

Both modes make a fresh terminal reverse-kernel network evaluation at the
stored terminal predecessor `x_{K-1}`. `fresh_terminal_sample` samples
`x_K ~ q_theta(. | x_{K-1}, s)` and evaluates `log|det J_f(x_K)|`.
`fresh_terminal_erf_gaussian` avoids that Monte Carlo noise: for diagonal
`q_theta = N(mu, diag(sigma^2))` and `f(x)=erf(kappa x)`, it uses

```math
E_q[\log|\det J_f(X)|]
=\sum_j\left[
\log\frac{2\kappa}{\sqrt\pi}
-\kappa^2(\mu_j^2+\sigma_j^2)
\right].
```

The estimate and terminal network pass are stop-gradient, so they update only
the temperature dual, not the actor through this auxiliary computation.
The exact transition equations, index mapping, schedule flags,
normalization inputs, and action options are documented in
[Diffusion SDE formulations and action semantics](sde_formulations.md).

The learned reverse kernel and the destination/reference kernel are

```math
q_\theta(y\mid z)
=
\mathcal N\!\left(y;\mu^q_\theta(z),
\operatorname{diag}((\sigma^q(z))^2)\right),
```

```math
p_\phi(x_i\mid y_i,s,i+1)
=
\mathcal N\!\left(x_i;\mu^p_\phi(y_i,s,i+1),
\operatorname{diag}((\sigma^p(y_i,s,i+1))^2)\right).
```

Their local path log-ratio is

```math
\ell_{\theta,\phi}(z,y)
=
\log q_\theta(y_i\mid z_i)-\log p_\phi(x_i\mid y_i,s,i+1).
```

## Bounded Beta kernels

DA-MDP:PPO, DA:RePPO, and DA-MDP:WPO can replace their diagonal Gaussian
kernels with independent Beta variables mapped to `(-1, 1)`:

```yaml
policy:
  use_beta_diffusion: true
  beta_prior_alpha: 2.0
  beta_prior_beta: 2.0
  beta_diffusion_schedule: cosine  # cosine or linear
  beta_min_concentration: 1.0
  beta_max_concentration: 10000.0
  beta_log_concentration_clip: 5.0
  beta_support_epsilon: 1.0e-6
  final_action_transform: raw_clip
```

For `u=(x+1)/2`, both local kernels are product-Beta distributions and their
log probabilities include the constant affine Jacobian `-d log 2`. Sampling
uses PyTorch's implicit pathwise `Beta.rsample`; entropy and rollout/current
KL are analytic. The actor predicts a logit-mean correction and a bounded
log-concentration multiplier. Concentrations and support values are guarded
by the configured floors and caps. The default concentration floor of `1.0`
excludes boundary-singular kernels. Lowering it to `0.5`, for example, permits
the U-shaped `Beta(0.5, 0.5)` kernel. In that regime the conditional mean lies
between its two boundary modes, so `beta_mean` is a deterministic transition
rule rather than a representative mode of the kernel.

Let `rho_j` denote an edge's signal retention in physical data-to-prior
order. Its fixed destination kernel has

```math
m_j=\mu_0+\rho_j(u-\mu_0),\qquad
\kappa_j={\kappa_0\over1-\rho_j^2},
```

where `mu_0` and `kappa_0` are the configured Beta prior mean and total
concentration. This preserves the prior's first two moments. Both available
schedules have cumulative signal one at data time and exactly zero at prior
time, so the final noising edge has `rho=0` and is exactly the configured
prior, independent of its input. The default prior is `Beta(2, 2)`.

Bounded Beta kernels do not apply tanh and feed the same bounded latent to the
critic and environment. During evaluation, `sde` samples every reverse kernel,
whereas `beta_mean` selects the exact conditional mean of every reverse kernel
after drawing the initial Beta prior. The Gaussian probability-flow ODE and
Gaussian WPO Fisher preconditioner are rejected rather than silently approximated.
`target_entropy_prior_std` is Gaussian-specific and must be null in bounded
mode.

Gaussian policy evaluation uses an explicit `eval_sampling` mode. The default
`gaussian_mean` mode draws the initial Gaussian prior and then selects the
exact conditional mean of every learned reverse kernel. `ode` instead applies
the probability-flow update, including the one-half score/control correction,
and `sde` samples every reverse kernel. Thus both deterministic transition
modes can still produce independent policy samples through their initial
Gaussian prior draws. The evaluation CLIs expose these choices as
`--eval-sampling`; periodic training evaluations use `--evaluation-sampling`.
For bounded Beta policies, the corresponding mean-chain mode is `beta_mean`.
By default, both mean-chain modes still draw their initial latent from the
configured prior. Pass `--use-prior-mean` to the standalone evaluation or
rendering commands (or `--evaluation-use-prior-mean` during training) to use
the prior mean as well. The combination with `gaussian_mean` or `beta_mean`
is a fully deterministic mean path. For Gaussian kernels, mean and mode
coincide. For Beta kernels they generally do not, so this option must not be
interpreted as a maximum-probability path when either concentration is at or
below one.

## Gaussian soft-box action barrier

As an opt-in alternative to Beta kernels, all DA-MDP algorithms can retain
Gaussian diffusion likelihoods while clipping the terminal environment action
and applying an analytic barrier to its raw latent:

```yaml
policy:
  prior_std: 0.5
  final_action_transform: raw_clip
  use_soft_box_action_barrier: true
  soft_box_action_bound: 1.2
  soft_box_action_temperature: 0.1
  soft_box_action_penalty_coef: 1.0
algorithm:
  target_entropy_factor: -8.0
  target_entropy_prior_std: null
```

For one raw coordinate `x`, half-width `B`, and wall temperature `delta`, the
normalized reference density and minimum-shifted barrier are

```math
p_{B,\delta}(x)
={1\over2B}\left[
\sigma\!\left({x+B\over\delta}\right)
-\sigma\!\left({x-B\over\delta}\right)
\right],
\qquad
\mathcal B(x)=\log p_{B,\delta}(0)-\log p_{B,\delta}(x).
```

The vector barrier sums over action coordinates. It is charged exactly once,
on the terminal augmented-MDP transition, as
`soft_box_action_penalty_coef * B(x_K)`. The environment and Q network receive
`clip(x_K, -final_action_clip, final_action_clip)`, while the raw `x_K` remains
in rollout storage for the barrier, Gaussian log probabilities, and analytic
KLs. For Q critics, the known barrier is kept outside the learned network:

```math
Q_{\rm eff}(s,x_K)
=Q_{\rm base}(s,\operatorname{clip}(x_K,-1,1))
-\lambda_{\rm box}\mathcal B(x_K).
```

This preserves an inward pathwise gradient after clipping makes the learned-Q
gradient zero outside the action range. The barrier is reward shaping, not an
entropy or Jacobian correction; entropy duals continue to use the raw
diffusion path. Metrics report coordinate/action clipping fractions, boundary
violations, and barrier magnitude. The option is rejected with tanh output or
bounded Beta diffusion.

The files in this directory describe:

- [Diffusion SDE formulations and action semantics](sde_formulations.md)
- [DA-MDP:PPO](ppo.md)
- [DA:RePPO](reppo.md)
- [DA-MDP:WPO](wpo.md), following arXiv:2512.02019
- [Implementation audit and fixes](implementation_audit.md)

## Action chunking

Every DA-MDP algorithm in this directory supports open-loop action chunks
through the common diffusion policy option:

```yaml
policy:
  action_chunk_size: 4  # default: 1
```

For an environment action dimension `d_a`, the final diffusion latent has
dimension `action_chunk_size * d_a` and represents

```math
A_t=(a_{t,0},\ldots,a_{t,C-1}).
```

All actions in the chunk are predicted from the same state `s_t`. The wrapped
vector environment executes them sequentially without querying the policy
again; the policy observes the state after the last valid action and then
predicts the next chunk. If an episode ends inside a chunk, later actions from
that stale chunk are discarded for that environment slot.

Learning uses the discounted macro reward

```math
R_t^{(C)}=\sum_{j=0}^{m_t-1}\gamma^j r_{t,j},
```

where `m_t <= C` is the number of valid actions before an episode boundary.
The environment-time bootstrap factor on the final diffusion row is
`gamma ** m_t`; intermediate diffusion rows retain gamma one. The configured
GAE lambda is similarly converted to real environment time: `lambda ** m_t`
is applied at every diffusion row in `environment_time` mode. Set
`algorithm.scale_gae_lambda_with_action_chunk: false` to retain an unscaled
per-chunk lambda instead. Other discount modes apply their usual augmented-MDP
convention using `gamma ** m_t` and the corresponding real-time lambda power.

`num_steps_per_env` counts policy decisions (chunks), whereas reported
environment steps, `max_env_steps`, checkpoint thresholds, and throughput
count the `C` sequential calls to the base environment. Episode returns and
lengths remain in base-environment units. The entropy and KL objectives apply
to the joint chunk distribution. Consequently, a target entropy originally
chosen per scalar action will usually need to be multiplied by `C` explicitly;
the implementation does not silently change a configured target.

Because vector environments step synchronously, slots that terminate before
the end of a chunk receive neutral zero actions for the remaining internal
steps. Those steps and rewards are excluded from the collected transition, so
actions sampled in one episode are never applied to the next episode.

## Normalization

Actor and critic statistics are independent. This matters when the critic has
privileged observations or uses a different observation group. For
`u in {actor, critic}`, the policy maintains Welford statistics for the state
and latent and constructs

```math
\widehat s^u
={s^u-\mu_s^u\over\sqrt{v_s^u+\epsilon}},
\qquad
\widehat x^u
={x-\mu_x^u\over\sqrt{v_x^u+\epsilon}}.
```

Each augmented transition stores a clone of the means and inverse standard
deviations that were current when that transition was collected. Optimization
reuses those exact affine transforms; normalization statistics never change
during an optimization epoch. The raw latent `x` is still used by the
diffusion integrator and all Gaussian likelihoods. The diffusion index is
represented by a Fourier embedding and is not empirically normalized.

Reward normalization is optional and is disabled in the released DMERL
TurningDoubleWell benchmark configurations. When enabled, it uses the complete
soft reward of one environment transition,

```math
\bar r_t^{soft}=\sum_{i=0}^{K-1}r_{t,i}^{soft},
\qquad
G_t=\gamma_R G_{t-1}+\bar r_t^{soft},
```

to estimate a running standard deviation `sigma_R`. The frozen rollout scale
used for target construction is

```math
\widetilde r_{t,i}^{soft}
=
\operatorname{clip}\left(
{r_{t,i}^{soft}\over \sigma_R+\epsilon},
-c_R,c_R
\right).
```

The clip is omitted when `reward_norm_clip` is unset. Dynamic reward
normalization is currently rejected by every diffusion-augmented algorithm.
Rescaling stored values alone is insufficient: a correct implementation must
also PopArt-rescale the live critic and its optimizer state and propagate the
same units through Q-gradient guidance and temperature. All released DA-MDP
presets already use `normalize_rewards: false`; ordinary non-diffusion PPO and
REPPO retain their existing reward-normalization support.

## Discounting

The user-selected default for this port is `environment_time`: preserve the
base-environment discount while applying trace decay at every diffusion row:

```math
\gamma_i=
\begin{cases}
1,&i=0,\ldots,K-2,\\
\gamma,&i=K-1,
\end{cases}
\qquad
\lambda_i=\lambda\quad\forall i.
```

This is intentionally distinct from both comparison modes:

```math
\texttt{released\ DMERL\ code}:\quad
\gamma_i=\gamma,\;\lambda_i=\lambda\quad\forall i,
```

```math
\texttt{paper}:\quad
\gamma_i=\gamma^{1/K},\;
\lambda_i=\lambda^{1/K}\quad\forall i.
```

Thus `environment_time` is a deliberate implementation choice, not a claim
that the executable JAX code or paper used that schedule.

## Signed entropy-target convention

The complete diffusion entropy lower-bound estimate includes the Gaussian
chain prior sampled by the current run:

```math
\widehat H_{\mathrm{lower}}
=H[p_{0,\mathrm{run}}]-K\,\mathbb E\left[
\log q_\theta(y_i\mid z_i)-\log p_\phi(x_i\mid y_i,s,i+1)
\right].
```

This is the statistic used by automatic temperature tuning when
`temperature_action_jacobian_estimator: disabled`. With either fresh-terminal
mode, the temperature statistic is instead

```math
\widehat H_{a,\mathrm{lower}}
=\widehat H_{\mathrm{path,lower}}
+\widehat{E[\log|\det J_f(X_K)|]}.
```

The configured numerical target is unchanged; it must be selected for the
chosen entropy domain. The terminal companion is conditioned on the stored
rollout predecessor, so this is an update-time current-policy surrogate, not
a fresh simulation of the complete current diffusion chain.

For a diagonal Gaussian prior with standard deviation `prior_std = sigma_0`
and full diffusion-latent dimension `d`,

```math
H[p_0]={d\over2}\log(2\pi e\sigma_0^2).
```

`target_entropy_factor` configures a signed per-policy-coordinate factor for
the path contribution (the second term). An explicit factor `c` resolves to
`H_path^* = c d_policy`, where `d_policy = d_a C` for action-chunk length
`C`. `null` selects the automatic factor `-8` rather than disabling the
constraint. The older `target_entropy` field remains an already-resolved
absolute path target so archived manifests keep their historical meaning;
the two explicit fields cannot be set together. The resolved full target uses
a fixed reference prior with `target_entropy_prior_std: 3.0` by default:

```math
H_{\mathrm{target}}
=H_{\mathrm{path}}^*+H[p_{0,\mathrm{ref}}],
\qquad
\sigma_{0,\mathrm{ref}}=3.
```

The lower bound continues to use the run's actual `prior_std`. Consequently,
changing the run prior leaves the numerical target fixed and requires the
learned path entropy to compensate for the prior-entropy change. Setting
`target_entropy_prior_std: null` restores the previous behavior of using the
run prior on both sides. Metrics expose `Entropy/lower_bound`,
`Entropy/path_target`, `Entropy/prior`, and `Entropy/prior_reference`.

`DAMDPPPO`, `DAMDPREPPO`, and `DAMDPWPO` default to `-8 d_a C`. Thus an
unchunked policy uses `-8 d_a`, while chunking scales the target with every
jointly generated action coordinate. More generally, a positive DMERL
`ent_target_mult=c` maps to

```math
\texttt{path_target_entropy}=-d_a C c,
\qquad
\texttt{resolved_target_entropy}=-d_a C c+H[p_{0,\mathrm{ref}}],
```

not to `+c`. This reference-prior convention is shared by `DAMDPPPO`,
`DAMDPREPPO`, and `DAMDPWPO`.

## Consecutive-policy KL

All trust-region and adaptive-rate decisions use the exact conditional
diagonal-Gaussian KL. The default `consecutive_kl_direction: forward` is

```math
D_{\mathrm{KL}}(q_{\mathrm{old}}\|q_\theta)
=
{1\over2}\sum_j
\left[
\log{\sigma_{\theta,j}^2\over\sigma_{\mathrm{old},j}^2}
+
{\sigma_{\mathrm{old},j}^2+
(\mu_{\mathrm{old},j}-\mu_{\theta,j})^2
\over\sigma_{\theta,j}^2}
-1
\right].
```

The diffusion-chain estimate sums conditional KLs along rollout-policy paths:

```math
\widehat D_{\mathrm{chain}}
=
\mathbb E_{\text{old path}}
\left[\sum_{i=0}^{K-1}
D_{\mathrm{KL}}(q_{\mathrm{old},i}\|q_{\theta,i})\right].
```

`consecutive_kl_direction: reverse` swaps the Gaussian arguments and evaluates

```math
\widehat D_{\mathrm{chain}}^{rev}
=
\mathbb E_{\text{rollout-visited }z}
\sum_{i=0}^{K-1}
D_{\mathrm{KL}}(q_{\theta,i}\|q_{\mathrm{old},i}).
```

Both directions are analytic by default. `DAMDPREPPO` additionally
supports `kl_estimator: sampled` with `kl_num_samples` Monte Carlo samples;
the legacy comparison uses four. The paper presets and executable DMERL WPO
reproduction use the forward analytic direction.

For trust-region actors, `actor_kl_clip_mode` selects

```math
\begin{aligned}
\texttt{value}:&\quad L=L_{\mathrm{primary}},\\
\texttt{full}:&\quad L=L_{\mathrm{primary}}+\alpha_{\mathrm{KL}}D,\\
\texttt{clipped}:&\quad
L=\mathbf 1[D\le\epsilon]L_{\mathrm{primary}}
+\mathbf 1[D>\epsilon]\alpha_{\mathrm{KL}}D.
\end{aligned}
```

`D` is either the configured local or chain KL estimate.  The diagonal
Gaussian KL already sums over every policy-action coordinate.  With action
chunking that vector has dimension `environment_action_dim * C`, so DA-MDP
interprets `kl_bound` as the `C=1` budget and uses

```math
\epsilon_{\mathrm{effective}}=C\,\epsilon_{\mathrm{configured}}
```

by default.  In other words, `kl_bound: 0.04` gives an effective bound of
`0.16` for `action_chunk_size: 4`.  This scales only for the extra chunk
coordinates; it does not multiply by the environment action dimension again.
Set `scale_kl_bound_by_action_chunk_size: false` to replay an archived config
whose numeric bound was already specified for the complete chunk.  The logged
metrics `Policy/configured_kl_bound`, `Policy/effective_kl_bound`, and
`Policy/kl_bound_action_chunk_multiplier` make the resolved convention
explicit.

## Forward-kernel trust region

All DA-MDP algorithms expose two independent trust-region estimators for the
destination/forward kernel.  The default `forward_kernel_constraint_type: kl`
is the original analytic conditional KL.  At the rollout edge
`(s, x_i, y_i)`, it compares the frozen rollout kernel
`p_old(. | y_i, s, i+1)` with the current kernel
`p_phi(. | y_i, s, i+1)`.  The default direction is

```math
D_i^p=D_{\mathrm{KL}}(p_{\mathrm{old},i}\|p_{\phi,i}).
```

`forward_kernel_kl_direction: reverse` swaps the Gaussian arguments.  The
names refer to the KL direction; both choices compare forward kernels and use
the exact diagonal-Gaussian expression.  `rollout_to_current` and
`current_to_rollout` are accepted unambiguous aliases.

The theory-matching alternative is
`forward_kernel_constraint_type: path_log_change`.  For rollout states `s_i`,
it samples complete paths `z_i^(m)` from the current reverse policy and
computes

```math
G_{c,r}(s,z)
=
\sum_{k=1}^{K}
\left[
\log \pi_c(a^k\mid a^{k-1},s)
-\log \pi_r(a^k\mid a^{k-1},s)
\right].
```

The L1 estimator is the direct sampled constraint from the theory appendix,

```math
\widehat C_{G,1}
=\frac{1}{BM}\sum_{i=1}^{B}\sum_{m=1}^{M}
|G_{c,r}(s_i,z_i^{(m)})|.
```

Every candidate reverse path is detached before the constraint is
differentiated.  Gradients act only through the explicit current forward log
densities; the reverse policy cannot reduce the penalty by moving its sampling
distribution during that backward pass.  Crucially, the local log-density
changes are summed over all `K` edges before applying the path penalty.
Multiplying one local KL or absolute log ratio by `K` is not equivalent.

`forward_kernel_path_penalty: l2` instead optimizes the smooth mean-square
form

```math
\frac{1}{BM}\sum_{i,m}G_{c,r}(s_i,z_i^{(m)})^2
\leq \delta_G^2.
```

The configured bound remains `delta_G`, and logs report the corresponding RMS
value.  By Cauchy--Schwarz,
`E[|G|] <= sqrt(E[G^2])`, so satisfying this RMS-L2 constraint also controls
the paper's L1 quantity.  L2 emphasizes large path changes and has a gradient
proportional to `G`; L1 remains the exact theory-facing default.

Both path estimators support `forward_kernel_path_state_reduction: mean`, the
smooth rollout-average relaxation used in the paper, or `max`, a minibatch
maximum of per-state conditional estimates that more closely approximates the
theoretical state supremum.  `forward_kernel_path_num_samples` selects `M`.

The feature is disabled by default.  For example, a clipped direct constraint
with an independent positive multiplier is enabled with

```yaml
algorithm:
  forward_kernel_kl_mode: clipped       # disabled | value | full | clipped
  forward_kernel_constraint_type: path_log_change # kl | path_log_change
  forward_kernel_kl_bound: 0.02         # delta_G; inherits kl_bound/desired_kl
  forward_kernel_path_num_samples: 4
  forward_kernel_path_penalty: l2       # l1 | l2
  forward_kernel_path_state_reduction: mean # mean | max
  # null inherits scale_kl_bound_by_action_chunk_size (true by default)
  scale_forward_kernel_kl_bound_by_action_chunk_size: null
  update_forward_kernel_kl_lagrangian: true
  # forward_kernel_kl_learning_rate: null # inherits kl_learning_rate/lagrangian_lr

policy:
  # init_alpha_forward_kernel_kl: null    # inherits init_alpha_kl
```

For the analytic alternative, keep `forward_kernel_constraint_type: kl` and
configure `forward_kernel_kl_direction` plus
`forward_kernel_kl_scope: local | chain` as before.  Direct path constraints
are intrinsically chain-level, so they ignore a local scope.  Writing explicit
values for either nullable setting overrides the inherited default.  The
multiplier is `alpha_forward_kernel_kl = exp(rho_p)` and is not shared with the
reverse-kernel multiplier.  With a log-coordinate L1 dual,

```math
L_{\rho_p}=\rho_p\,\operatorname{sg}(\epsilon_p-\widehat D_p).
```

For L2, the dual compares the mean square to `epsilon_p ** 2`, while reported
constraint values remain RMS.  In clipped mode, the primary gradient entering
through the forward-kernel computational path is used only while the selected
per-state constraint is inside its budget.  Outside the bound, that path
receives only the selected L1 or L2 penalty gradient.  Reverse-kernel paths,
the critic, entropy updates, and the existing reverse-kernel trust region
remain independent.  This path-wise definition also handles a diffusion
coefficient that affects both kernels: the forward contribution is gated
without erasing an otherwise valid reverse contribution to the same
underlying tensor.

`full` always adds the selected forward-kernel penalty, `value` computes the
constraint and can update its dual without adding an actor penalty, and
`disabled` avoids the computation unless its dual update is explicitly
enabled.  The estimator-independent value is logged as
`ForwardKernelTrustRegion/value`.  Direct-path diagnostics include
`ForwardKernelPath/abs_log_change`, `ForwardKernelPath/rms_log_change`,
`ForwardKernelPath/mean_square_log_change`, and
`ForwardKernelPath/state_max`.  Existing `ForwardKernelKL/*` metrics remain
for compatibility with analytic-KL dashboards.

For the analytic estimator, rollout forward-kernel parameters are stored with
each transition so the KL is reconstructed without reevaluating the frozen
destination kernel.  Its two action-sized buffers are allocated lazily.  The
direct path estimator instead evaluates the frozen rollout forward policy on
fresh candidate reverse paths and therefore does not allocate those rollout
parameter buffers.

## Minibatch update order

`DAMDPREPPO`, `DAMDPWPO`, and `DMERLMaxEntWPO` optimize the Q critic first in
each minibatch and then optimize the actor with critic parameters frozen. This
matches the executable DMERL Q-algorithm order and lets the actor see the
freshest Q estimate. `DAMDPPPO` keeps PPO's actor-then-value-critic order.
