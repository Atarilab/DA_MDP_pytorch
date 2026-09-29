# Implementation Audit

This audit names the codebase for every finding. “DMERL” below means the
inspected JAX reference under `the original DMERL implementation`; “pre-split code”
means the pre-existing PyTorch implementation. None of the first two sections
describes a defect introduced by the new diffusion port.

## Confirmed findings in the DMERL JAX reference

The DA-PPO findings below are in
`DMERL/src/jaxrl/DA_MDP_PPO.py`:

- With `use_kl_regularization=true`, `lagrangian_loss` is initialized to zero
  and added unchanged. The same branch can report a `kl` value that is assigned
  only in the opposite branch. This is a DA-PPO KL-regularization bug in DMERL,
  not in the pre-split PPO implementation.
- Rollout soft reward can multiply the path log-ratio by an environment-time
  entropy discount, but minibatch advantage reconstruction and the
  destination correction omit that factor. The destination correction also
  omits the true-terminal entropy mask. The port uses the same `gamma_i` and
  termination mask in all three places.
- `valid_mask = 1 - truncated` removes time-limit transitions from actor and
  critic regression even though the return calculation bootstraps those
  transitions. The port stops the GAE trace at a timeout, uses the terminal
  observation for bootstrap, and keeps the transition as a loss sample.
- When `normalize_advantages=false`, the code still subtracts the minibatch
  mean and only skips division by the standard deviation. The DA-PPO port
  reproduces that behavior exactly: `false` centers without scaling, while
  `true` both centers and scales.
- `_rsl_gaussian_kl` computes
  `log(sigma / old_sigma + 1e-5)`. Identical policies therefore have a
  positive KL contribution `log(1 + 1e-5)` per action dimension. The port
  clamps valid scales once and then applies the exact Gaussian expression
  without adding epsilon inside the logarithmic ratio.
- Reward normalization updates a persistent normalization state, but the
  rollout loss scale is separately recomputed from the current rollout.
  Configured reward clipping is not consistently applied to the rewards used
  for targets. The port snapshots one scale for target construction and
  applies optional clipping after division.
- `next_emb` is already the feature of the collected immediate successor.
  `build_rollout_aux_targets` shifts that tensor by a further `diff_steps`
  before using it as `next_state_emb`, producing an extra-shifted auxiliary
  target. The port indexes the immediate serialized successor exactly once.

The following scalar-critic shape finding is in
`DMERL/src/jaxrl/reppo_helpers/learning_DA_MDP_REPPO.py`:

- In the non-HL scalar branch, `critic_update_loss` can have shape `(B, 1)`
  while the truncation mask has shape `(B,)`. Multiplying them broadcasts to
  `(B, B)`. The PyTorch port keeps all per-sample scalar losses and masks in
  `(B, 1)` form before reduction.

### Learned destination-kernel target leakage in DMERL

This issue spans `DMERL/src/networks/jax_models_DMERL.py`'s
`integrate_one_step`, `DiffusionModel.backward_model`, and the learned backward
control network.

At diffusion step `i`, the observation dictionary contains
`orig_actions=x_i` and `normed_actions=normalized(x_i)`. After sampling
`y_i=x_{i+1}`, `integrate_one_step` creates `obs_new` by shallow-copying that
dictionary and incrementing only `diff_time_step`. It correctly passes `y_i`
as the explicit `x` argument to `backward_model`, but it does not replace
`normed_actions`.

Consequently the backward control receives

```math
(s,\;y_i,\;i+1,\;\operatorname{normalize}(x_i))
```

while its Gaussian is scored at that same `x_i`:

```math
\log p_\phi(x_i\mid y_i,s,i+1).
```

The destination `x_i` is therefore both the supervision target and a neural
input. A learned control can copy the target into its predicted mean and
artificially increase likelihood without learning the conditional destination
kernel. Passing `y_i` correctly as one argument does not remove the leak,
because `x_i` remains in the copied observation features. The released
TurningDoubleWell setting has `learn_backward=false`, so the shortcut is
dormant there; it becomes a real failure mode as soon as the backward process
is learned.

The PyTorch port builds destination context only from

```math
(s,\;y_i,\;i+1)
```

and never supplies `x_i` to the destination control. `x_i` is used only as the
Gaussian likelihood target.

## DMERL design differences and improvement suggestions

These points are not labeled as implementation bugs:

- The standalone DMERL `TanhClipAction` wrapper returns its input unchanged,
  but the active `MjxDiffEnvWrapper` independently applies `tanh` and clips
  the final diffusion latent before stepping TurningDoubleWell. The
  executable-code presets therefore use `tanh_clip` (`1.0` for DA-PPO and
  `0.999` for REPPO/WPO). Although the paper-VP equations use a raw final
  latent, the repository now enforces `tanh_clip` for every configuration with
  model-side action squashing disabled so no unbounded latent is sent to an
  environment.
- The released TurningDoubleWell figure compositor has two DA-PPO slots: its
  nonzero-temperature DME-PPO checkpoint uses SDE, while the separate
  zero-temperature DPPO checkpoint uses the probability-flow ODE with
  `drift + 0.5 * control`. REPPO/WPO also use SDE. It then plots `tanh(x_K)`
  without the REPPO/WPO training wrapper's `0.999` guard clip. The evaluation
  tool exposes `--diffusion-sampler auto|sde|ode`; `auto` reproduces the
  method-and-temperature choices, while behavior returns still use the
  configured training action transform.
- The DMERL control receives the current raw latent as its explicit `x`
  argument while also receiving the normalized latent through
  `normed_actions`. The source-compatible port reproduces this duplicated
  raw-plus-normalized conditioning when `dmerl_architecture: true`,
  `sde_formulation: dmerl_langevin`, and
  `dmerl_duplicate_raw_latent: true`. The paper-VP control does not duplicate
  the raw latent as a neural feature.
- The executable DMERL augmented return applies `gamma` and `lambda` at every
  diffusion row when environment-time discounting is disabled. The paper uses
  K-th roots. The user-selected port default instead applies `gamma` only on
  the final row and `lambda` on every row. All three modes are explicit.
- The executable WPO path samples current-policy score locations and its
  benchmark command uses reverse consecutive-policy KL. The paper objective
  uses rollout-policy locations and forward KL. `DAMDPWPO` exposes both
  choices rather than silently conflating them.
- The WPO source configuration constructs critic auxiliary heads but sets
  their loss multiplier to zero. The source preset retains those inert
  parameters for architecture parity; the port skips their target/loss
  computation whenever the coefficient is zero.
- DMERL calls `randomize_env_steps`, but for TurningDoubleWell that helper
  mutates only `state.info["steps"]`; termination uses `state.t`, and the info
  field is overwritten on the next step. The call is therefore an executable
  no-op for episode phase. The pre-split runner randomizes the real timeout counter,
  so source-faithful TDW presets explicitly set
  `init_at_random_ep_len: false`.
- DA-PPO performs an additional runtime merge after Hydra composition. That
  merge makes `DA_MDP_PPO/overrides/default.yaml`'s
  `aux_loss_mult=0.35` effective over the root file's visible `0.5`; the TDW
  CLI does not override it. Both source PPO presets therefore use `0.35`
  while retaining this port's corrected auxiliary targets and masks.
- DMERL's DA-PPO critic selection must be read from the complete launch, not
  from the base YAML or Python dataclass in isolation. The base YAML contains
  `use_categorical_value=false` and `hl_gauss=true`, while the Python
  dataclass defaults `hl_gauss` to false. The recorded TurningDoubleWell
  launch explicitly passes `use_categorical_value=true`, `vmin=-100`,
  `vmax=200`, and `num_bins=301`; the merged runtime setting is therefore
  categorical HL-Gauss, and its active loss is soft-target cross entropy.
  The scalar branch is PPO clipped MSE and has no categorical support range.
  The port exposes the recorded HL-Gauss benchmark, scalar clipped-MSE
  ablation, and paper un-clipped-MSE ablation as separate presets.
- DMERL contains optional inverse-Fisher gradient machinery in its diffusion
  model. The paper WPO update relies on the REPPO trust region, so the port
  does not add this preconditioner. It can be studied later as an ablation.
- Every Q critic omits the current latent `x_i` and uses the source-compatible
  `Q(s,i,y_i)` input, where `y_i` is the proposed denoise action. In the
  executable-DMERL REPPO/WPO presets, `y_i` is passed raw
  (`critic_latent_normalization=false`). DA-PPO uses a value critic rather
  than this Q-action input.
- Diffusion observation and reward normalizers are not yet synchronized
  across distributed ranks. Multi-GPU diffusion training with normalization
  can therefore give different normalized inputs and critic units to the same
  gradient-reduced model. The TurningDoubleWell protocol is single-GPU and is
  unaffected. Distributed support should either globally merge Welford/EMA
  sufficient statistics or explicitly reject normalized multi-GPU runs.
- Dynamic reward normalization is rejected for diffusion-augmented
  algorithms. The former path converted stored rollout values without
  PopArt-rescaling the live critic, its optimizer state, Q-gradient guidance,
  or temperature. All released/source benchmark presets already disable it.
  Exact future support should add those coupled unit conversions rather than
  re-enabling the partial conversion.
- The executable-DMERL presets now learn the identifiable ratio
  `eta=dt/friction` directly through `softplus(raw_eta)`. The configured `dt`
  and `friction` initialize it but are then fixed. Legacy `learn_dt` and
  `learn_friction` modes remain available only for source-reproduction
  ablations. Positive `eta`/`delta` schedules are unbounded above; their logged
  extrema should be monitored and optional bounds or regularization are
  sensible stability extensions.
- Target-SNIS methods should monitor normalized ESS and target-weight entropy.
  If ESS repeatedly collapses, increasing candidate count adaptively or
  tempering/clipping log weights is preferable to trusting a few candidates.
- A learned destination process should be monitored for scale collapse and
  validated with held-out conditional likelihood, even after removing target
  leakage.

## Confirmed KL corrections retained in this project

Before the split, `rsl_rl/algorithms/reppo.py` estimated consecutive-policy KL
from four sampled actions, while `rsl_rl/algorithms/ppo.py` used an otherwise
analytic Gaussian expression with epsilon inserted inside the logarithmic
scale ratio.

Those paths now use the shared exact diagonal-Gaussian KL implementation.
`DMERLMaxEntWPO`'s `analytic` estimator already used PyTorch's closed-form
Gaussian KL and did not have this defect.
