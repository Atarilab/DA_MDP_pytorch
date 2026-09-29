# Diffusion SDE Formulations and Action Semantics

The policy exposes two diffusion kernels through `sde_formulation`. The
default, `paper_vp`, follows the variance-preserving discretization in
[arXiv:2512.02019](https://arxiv.org/abs/2512.02019).
`dmerl_langevin` reproduces the transition equations used by the executable
JAX reference.

## Chain indices

Storage uses a forward-running chain index

```math
i=0,\ldots,K-1.
```

For `paper_vp`, this row is mapped to the paper index

```math
k=K-i.
```

Thus the current stored latent and sampled next latent are

```math
x_i=a^k,\qquad y_i=a^{k-1}.
```

The reverse kernel at row `i` uses coefficient `k`, while its paired forward
or destination density uses coefficient `k-1`. This is why the paper schedule
contains `K+1` entries, indexed from zero through `K`.

For `dmerl_langevin`, the diffusion index is the stored index `i` itself.
`step` always means the increasing storage index; `diffusion_index` is the
index supplied to the selected SDE and to the time-conditioned networks.

## Shared transition coefficients

By default, the generating and destination kernels use their respective
endpoint coefficients. The alternative interval convention is enabled with

```yaml
policy:
  use_shared_transition_coefficient: true
```

In this mode, both Gaussian kernels on one transition use the generating
edge's effective coefficient and noise scale. For `paper_vp`, both use
`delta_k`; for `dmerl_langevin`, both use `eta_i`. The destination drift and
learned control, when present, are still evaluated at the destination
endpoint.

This option interprets each configured discrete `delta_k` or `eta_i` as the
coefficient already integrated over that edge. It does not numerically
integrate or apply quadrature to a continuously varying schedule.

## Paper VP formulation

Set

```yaml
policy:
  sde_formulation: paper_vp
  prior_std: 2.2
  vp_beta_start: 0.1
  vp_beta_end: 1.0
  learn_vp_beta: true
  vp_auto_dt: true
  vp_total_time: 1.0
  learn_vp_dt: false
  vp_noise_scale: 2.2
```

The separately represented integration quantities are

```math
\delta_k=\beta_k\Delta_k,\qquad k=0,\ldots,K,
```

where `beta` denotes the drift/noise-rate coefficient, `Delta` is the
integration interval, and lower-case `delta` is only their effective product.
With noise scale `nu=vp_noise_scale`, the learned reverse kernel is

```math
q_\theta(a^{k-1}\mid a^k,s,k)
=
\mathcal N\!\left(
a^{k-1};
\left(1+\frac12\delta_k\right)a^k
+\nu^2\delta_k u_\theta(s,a^k,k),
\nu^2\delta_k I
\right).
```

The paired fixed forward density, scored at `a^k`, is

```math
p(a^k\mid a^{k-1},s,k-1)
=
\mathcal N\!\left(
a^k;
\left(1-\frac12\delta_{k-1}\right)a^{k-1},
\nu^2\delta_{k-1}I
\right).
```

There is no learned destination-control network in this formulation, so
`learn_destination: true` is rejected.

When `vp_beta` is omitted, `vp_beta_start` and `vp_beta_end` linearly
initialize `beta_0,...,beta_K`. With `learn_vp_beta: true`, every coefficient
and action dimension is then an independent positive parameter; the linear
shape is an initialization, not parameter sharing. `vp_beta` may instead be
a scalar, a length-`K+1` scalar schedule, or a `(K+1, action_dim)` schedule.

With `vp_auto_dt: true`,

```math
\Delta_k={T\over K},
\qquad T=\texttt{vp_total_time},
```

for all schedule entries. This makes the initial integration interval
automatically track the chosen number of reverse steps. With
`vp_auto_dt: false`, `vp_dt` must be a positive scalar or length-`K+1`
schedule.

The default learns `beta` and keeps `Delta` fixed. The inverse ablation is
available with

```yaml
learn_vp_beta: false
learn_vp_dt: true
```

If learned from the automatic schedule, every `Delta_k` starts at `T/K` but
is subsequently independent; their sum is not constrained to remain `T`.
Learning both `beta` and `Delta` is rejected because each Gaussian identifies
only their product `delta_k`.

If `vp_noise_scale` is omitted, it defaults to `prior_std`.

## Executable-DMERL Langevin formulation

The source-compatible alternative is selected with

```yaml
policy:
  sde_formulation: dmerl_langevin
  dt: 0.01
  normalize_dt: true
  friction: 0.4
  learn_dt: false
  learn_friction: false
  learn_eta: false
```

### Automatic and cosine-squared `dt` initialization

The default `dt_schedule: auto` resolves according to the transition-
coefficient parameterization:

- `use_shared_transition_coefficient: false` uses the explicit scalar or
  vector in `dt`;
- `use_shared_transition_coefficient: true` with executable-DMERL uses the
  cosine-squared schedule.

This makes the shared-beta setting select the smooth schedule without
preventing an explicit override. Its endpoints are configured with

```yaml
policy:
  dt_schedule: auto
  dt_schedule_start: 0.125
  dt_schedule_end: 0.02125
  use_shared_transition_coefficient: true
```

For reverse edge `i=0,...,K-1`, it constructs

```math
w_i=
\frac{1+\cos(\pi i/(K-1))}{2}
=\cos^2\left(\frac{\pi i}{2(K-1)}\right),
\qquad
dt_i=dt_{\min}+(dt_{\max}-dt_{\min})w_i.
```

Thus this is the ordinary half-cosine interpolation, which is already a
`cosine^2` function by the half-angle identity. `squared_cosine` remains an
accepted spelling for compatibility and has the same meaning. With
`learn_dt: true` and `per_step_dt: true`, the resulting entries are
independently learned after initialization.

The DMERL schedule is normalized independently for each action dimension:

```math
\bar {dt}_{i,j}
=
\frac{dt_{i,j}}{\sum_{r=0}^{K-1}dt_{r,j}},
\qquad
\sum_{i=0}^{K-1}\bar {dt}_{i,j}=1.
```

For the default eight-step cosine-squared endpoints `0.125` and `0.02125`,
the raw sum is `S=0.585`; the kernel uses the entries divided by `0.585`.
Normalization is also reapplied after every legacy learned-`dt` update.
`normalize_dt: false` remains available only for reproducing older runs.

Set `dt_schedule: explicit` to force `dt` even in shared-coefficient mode, or
set `dt_schedule: cosine_squared` to force the cosine-squared initialization
in endpoint-coefficient mode. Paper VP continues to resolve `auto` to its
existing explicit setting because these `dt` schedules belong only to the
executable-DMERL formulation.

### Released cosine schedule

The exact schedule used by the released DA:RePPO implementation is
available without listing every timestep explicitly:

```yaml
policy:
  diffusion_steps: 8
  dt: 0.125
  dt_schedule: released_cosine
  learn_dt: false
```

For base step size `dt`, this selector uses the released constants
`min=0.001`, `s=0.008`, and power `2`:

```math
t_i={K-i\over K},\qquad
c_i=0.999\cos^2\!\left(
{\pi\over2}{1.008-t_i\over1.008}
\right)+0.001,\qquad
dt_i=dt\,c_i.
```

For `K=8` and `dt=0.125`, the unnormalized entries are
`[0.1249805933, 0.1197122605, 0.1058792059, 0.0855545138,
0.0617841345, 0.0381304045, 0.0181381789, 0.0048035831]`.
The released implementation evaluates only steps `0,...,K-1`, so the final
transition uses `t=1/K`, not `t=0`. This is an endpoint off-by-one relative to
the apparent schedule minimum: at `K=8`, the last multiplier is
`0.0384286`, or `38.43` times the nominal `0.001` minimum. With released
`friction=1`, the final Langevin innovation therefore has standard deviation
`sqrt(2 eta_7)=0.0980`, rather than the `0.0158` that evaluating the nominal
`t=0` endpoint would produce. The `released_cosine` selector intentionally
reproduces the effective released behavior for experiment compatibility.
The previous selector names remain accepted as compatibility aliases for old
manifests. This selector requires
a scalar base `dt`; use `explicit` for a user-provided vector. With the
default `normalize_dt: true`, `dt` and friction are rescaled together, so the
effective Langevin coefficients `eta=dt/friction` remain exactly those of the
released schedule. Set `normalize_dt: false` only when the stored raw `dt`
values themselves must match the release.

For

```math
\eta_i={\mathrm{dt}_i\over\mathrm{friction}_i},
\qquad
\nabla_x\log p_0(x)=-{x\over\mathrm{prior\_std}^2},
```

the recommended learnable-coefficient configuration directly parameterizes
the identifiable quantity `eta`:

```yaml
policy:
  dt_schedule: auto
  normalize_dt: true
  friction: 0.4
  learn_eta: true
  per_step_eta: true
```

It is initialized exactly as `eta_i = dt_i / friction_i`, then represented as
`eta = softplus(raw_eta)` so it remains positive. With `per_step_eta: true`
(the default), every entry is independent; with `per_step_eta: false`, one
positive scale multiplies the initialized schedule. Direct `eta` learning cannot
be combined with `learn_dt` or `learn_friction`, since the Gaussian kernel only
identifies their ratio. The legacy `learn_dt` and `learn_friction` modes remain
available for reproducing older configurations.

To preserve the meaning of the user-facing, pre-normalization friction, the
kernel automatically rescales its effective friction with the same
normalization factor:

```math
dt_i'=\frac{dt_i}{S},
\qquad
f'=\frac{f}{S}
\quad\Longrightarrow\quad
\frac{dt_i'}{f'}=\frac{dt_i}{f}.
```

The configuration therefore continues to show the intended physical
friction. The new default is `friction: 0.4`. For the cosine-squared raw sum
`S=0.585`, the kernel uses the effective value
`0.4 / 0.585 = 0.683760684`. For comparison, preserving the earlier
user-facing `0.30` or `0.25` values would produce effective frictions
`0.512820513` and `0.427350427`, respectively.

the reverse transition is

```math
q_\theta(y_i\mid x_i,s,i)
=
\mathcal N\!\left(
y_i;
x_i+\eta_i[
\nabla_{x_i}\log p_0(x_i)+u_\theta(s,x_i,i)
],
2\eta_i I
\right).
```

Its destination density is

```math
p_\phi(x_i\mid y_i,s,i+1)
=
\mathcal N\!\left(
x_i;
y_i+\eta_{i+1}[
\nabla_{y_i}\log p_0(y_i)+g_\phi(s,y_i,i+1)
],
2\eta_{i+1}I
\right).
```

For a fixed destination kernel, `g_phi=0`. When it is learned, its context is
constructed from `(s,y_i,i+1)`; the likelihood target `x_i` is never supplied
to the network. `per_step_eta`, the legacy `per_step_dt` and
`per_step_friction`, and
`reuse_terminal_diffusion_coefficient` expose the schedule variants required
to reproduce the JAX reference.

DA-MDP:WPO requires the endpoint/non-shared convention and an independent
terminal coefficient. Consequently it rejects both
`use_shared_transition_coefficient: true` and
`reuse_terminal_diffusion_coefficient: true`. For `K` reverse transitions the
WPO kernel therefore owns `eta_0, ..., eta_K`; `eta_K` belongs to the terminal
destination kernel and does not add another rollout transition.

## Normalization and time conditioning

The actor and critic keep separate Welford statistics for state and latent
features. Every rollout row stores the affine normalization snapshots used
when it was collected, and optimization reuses those snapshots. Gaussian
means, integration, likelihood targets, and final actions always use raw
latents.

Normalization uses

```math
\widehat x={x-\mu\over\sqrt{v+\epsilon_{\mathrm{norm}}}},
\qquad
\epsilon_{\mathrm{norm}}=\texttt{normalization_epsilon}.
```

The default and DA-PPO source preset use `1e-8`. The executable-DMERL
REPPO/WPO presets use `1e-2`, matching their `DiffNormalizeVec` wrapper.

The generic control and critic networks receive normalized state and latent
features plus a Fourier embedding of `diffusion_index`. With
`dmerl_architecture: true` and `dmerl_duplicate_raw_latent: true`, the
source-compatible Langevin control additionally receives the raw latent,
matching the JAX actor's simultaneous explicit-raw and normalized-action
conditioning. Time indices are embedded and are not normalized with running
statistics.

The historical source-compatible actor used
`actor_hidden_dims: [256, 256, 256]`. Future DA-MDP:PPO, DA:RePPO, and
DA-MDP:WPO benchmark presets default to `[512, 512, 512]`; explicit historical
and smoke configurations retain their recorded widths. The generic critic default is
`critic_hidden_dims: [512, 512]`. These fields also control the DMERL network
sizes: every actor entry creates one GELU hidden layer, while the two critic
entries select the hidden and feature widths of the two-linear backbone. The
critic hidden width is reused by the value/HL-Gauss and auxiliary heads, so a
width ablation scales the complete critic rather than only its encoder.

A Q critic always represents

```math
Q(s,i,y_i),
```

where `s` is the critic observation, `i` is the embedded diffusion time, and
`y_i` is the proposed denoise action. The current latent `x_i` is deliberately
omitted from every Q critic. The executable-DMERL REPPO/WPO configurations set
`critic_latent_normalization: false`, so the proposed Q action `y_i` is passed
raw. Their actor still consumes the configured normalized current-latent
feature. The DA-PPO value critic is unaffected because it has no Q-action
input.

## Final environment action

All Gaussian DA-MDP methods use a smooth bounded terminal map:

```math
a_t=f(x_{t,K}),
```

where `final_action_transform` selects `tanh_clip`, `erf`, or `smooth_box`:

```math
f_{\tanh}(x)=\tanh x,
\qquad
f_{\rm erf}(x)=\operatorname{erf}(\kappa x),
```

```math
f_{B,\delta}(x)
=\frac{\delta}{B}\left[
\operatorname{softplus}\!\left(\frac{x+B}{\delta}\right)
-\operatorname{softplus}\!\left(\frac{x-B}{\delta}\right)
\right]-1.
```

The corresponding parameters are `final_action_erf_scale`,
`final_action_smooth_box_bound`, and
`final_action_smooth_box_temperature`. Configurations combining ordinary
Gaussian diffusion with `final_action_transform: raw_clip` are rejected.
Every Q critic receives the selected `f(y_i)` as its denoise-action input.

`algorithm.include_action_transform_jacobian: true` changes the actor target
measure by subtracting the terminal `log|det J_f|` from the local path
log-ratio. It also supplies the same terminal score to local-target and
prior-to-terminal-Q guidance. This correction is applied only on diffusion
row `K-1`. It requires `final_action_clip: 1.0`; otherwise the subsequent hard
clip would invalidate change of variables. With the flag disabled (the
default), the selected environment transform still executes, but the target
remains in latent space.

In arXiv:2606.22630, Appendix E uses

```math
\kappa=\left(2\int_0^1\sigma^2(\tau)\,d\tau\right)^{-1/2}
=\frac{1}{\sqrt{2\bar\sigma_1^2}}.
```

The paper's main algorithm writes `erf(X_1)`, hence `kappa=1`, for its
reference terminal variance `bar_sigma_1^2=1/2`. This scaling is what makes
its reference-density/Jacobian ratio constant. It is not generally implied
by a discrete DA-MDP schedule, but can be selected here with
`policy.final_action_erf_scale: 1.0`.

For a discrete Gaussian reference chain, compute its terminal variance before
borrowing the paper's numerical coefficient. With zero initial control, the
executable-DMERL update gives the per-coordinate recurrence

```math
v_{i+1}
=
\left(1-\frac{\eta_i}{\sigma_0^2}\right)^2v_i+2\eta_i,
\qquad v_0=\sigma_0^2,
```

and the reference-matched erf coefficient is
`kappa=(2 v_K)^(-1/2)`. For the HopperHop chunk-4 cosine-schedule configuration with
`prior_std=2.5`, this gives `v_K approximately 6.2579` and
`kappa approximately 0.28266`. The historical 2026-08-19 estimator campaign
used `kappa=1`; its roughly `-98` initial 16-dimensional Jacobian is therefore
the expected consequence of a scale-mismatched transform, not Monte Carlo
estimator failure. The corrected no-chunk campaign explicitly uses
`policy.final_action_erf_scale: 0.2826633445764883`,
`policy.action_chunk_size: 1`, and
`algorithm.target_entropy_prior_std: 2.5`, matching the Gaussian prior standard
deviation. With target factor `-4` and four policy coordinates, its total
path-entropy target is approximately `-6.66`. The reference-matched `kappa`
does not change when chunking is removed because the same scalar variance
recurrence applies independently to every action coordinate.

Automatic temperature tuning uses the pre-transformed latent-path entropy
lower bound by default:

```yaml
algorithm:
  temperature_action_jacobian_estimator: disabled
```

`fresh_terminal_sample` adds a stop-gradient Monte Carlo terminal Jacobian
from a fresh current reverse-kernel evaluation at each minibatch update. For
an erf terminal transform, `fresh_terminal_erf_gaussian` uses the exact
conditional Gaussian expectation

```math
\sum_j\left[
\log\frac{2\kappa}{\sqrt\pi}
-\kappa^2(\mu_j^2+\sigma_j^2)
\right]
```

from the same fresh network pass, avoiding terminal-sample variance. Both
options require `include_action_transform_jacobian: true` and change the
temperature statistic to the transformed-action entropy lower bound.

Its DA-PPO TurningDoubleWell bound is `1.0`; the REPPO/WPO source presets use
`0.999`. This tanh is applied by the active `MjxDiffEnvWrapper` at the final
augmented step. The separately defined `TanhClipAction` wrapper is a no-op,
but it is not the wrapper responsible for final-action execution.

For released-figure parity, the evaluator distinguishes the two DA-PPO slots
in `make_tdw_paper_figures.py`. The regular nonzero-temperature DME-PPO slot
uses SDE sampling. The separate zero-temperature DPPO slot uses the DMERL
probability-flow ODE,

```math
x_{i+1}
=x_i+\eta_i\left[
\nabla_{x_i}\log p_0(x_i)+\frac12u_\theta(s,x_i,i)
\right],
```

while REPPO/WPO use SDE sampling. With `--diffusion-sampler auto`, this port
selects ODE only for fixed zero-temperature source DA-PPO and SDE otherwise;
either choice can be overridden explicitly. The ODE prior remains stochastic.
The raw histogram postprocess is `tanh(x_K)` without the optional `0.999`
training guard; episodic behavior uses the configured training action instead.

For Paper VP, explicit ODE evaluation uses the formulation-matched reverse
probability-flow step

```math
x_{k+1}
=
\left(1+\frac{\delta_k}{2}\right)x_k
+\frac12\nu^2\delta_k u_\theta(s,x_k,k),
\qquad
\delta_k=\beta_k\Delta_k.
```

As with the executable-DMERL evaluator, the initial Gaussian prior sample is
retained while conditional transition noise is removed.
