# DA-MDP:PPO

DA-MDP:PPO is PPO on the diffusion-augmented MDP. Its three actor-loss modes
are alternative estimators of the same local path-regularized gradient and
must not be combined. It is not equivalent to applying ordinary PPO to the
final environment action.

## Soft reward and GAE

With a frozen rollout policy, every augmented row stores

```math
r_i^{soft,old}
=r_i-\alpha\ell_{\mathrm{old},i},
\qquad
\ell_{\theta,\phi,i}
=\log q_\theta(y_i\mid z_i)-\log p_\phi(x_i\mid y_i,s_i).
```

Here `r_i=0` on intermediate diffusion steps, and `r_i` is the environment
reward on the final step. The current-row path cost is undiscounted; the return
still uses the configured augmented-MDP `gamma_i` and `lambda_i`.

The augmented-state value target is built with

```math
\delta_i
=r_i^{soft,old}
+\gamma_i(1-\mathrm{terminated}_i)V_{\mathrm{boot}}(z_{i+1})
-V_{\mathrm{old}}(z_i),
```

```math
A_i
=\delta_i+
\gamma_i\lambda_i(1-\mathrm{boundary}_i)A_{i+1},
\qquad
y_i^V=V_{\mathrm{old}}(z_i)+A_i.
```

True terminals do not bootstrap. Time-limit truncations bootstrap from the
pre-reset terminal observation, stop the GAE trace, and remain valid actor and
critic training samples.

## Common advantage reconstruction

A second GAE pass reconstructs and stores `A_i^{raw}` from unscaled soft
rewards and raw-unit rollout values. Dynamic reward normalization is rejected
for DA-MDP algorithms until all critic and temperature units can be converted
with PopArt semantics. Removing the old immediate path cost gives

```math
B_i
=A_i^{raw}-r_i^{soft,old}+r_i
=A_i^{raw}+\alpha\ell_{\mathrm{old},i}.
```

Modes 1 and 2 replace it by the current immediate soft reward,

```math
A_{\theta,\phi,i}=B_i-\alpha\ell_{\theta,\phi,i},
```

whereas Mode 3 uses `B_i` and handles the complete current path term in a
separate loss. Only the current row is reconstructed; future rollout-time path
costs already contained in GAE remain frozen.

## Reverse-kernel PPO term

Define separate successor and reward masks

```math
\rho_i(\theta)
=
\exp\left[
\log q_\theta(y_i\mid z_i)
-\log q_{\mathrm{old}}(y_i\mid z_i)
\right].
```

Matching DMERL, both normalization branches subtract the current minibatch
mean. With `normalize_advantage_per_mini_batch=false`,

```math
\widehat B_i=B_i-\operatorname{mean}_{\mathcal B}(B),
```

while `true` additionally divides by the minibatch standard deviation:

```math
\widehat B_i=
\frac{B_i-\operatorname{mean}_{\mathcal B}(B)}
{\operatorname{std}_{\mathcal B}(B)+10^{-8}}.
```

The advantage is then detached and the reverse kernel minimizes

```math
L_q
=-\mathbb E
\left[
\min\left(
\rho_i\widehat B_i,\,
\operatorname{clip}(\rho_i,1-\epsilon,1+\epsilon)\widehat B_i
\right)
\right].
```

## Actor-loss modes

Exactly one mode is selected. Mode 1 is the default:

```yaml
algorithm:
  entropy_actor_loss_mode: soft_advantage_fresh_forward
  scale_entropy_loss_by_advantage_std: true
```

Write the common PPO term as

```math
L_{\mathrm{PPO}}(C)
=-\mathbb E_{\mathrm{old}}
\left[\min\left(\rho_i\widehat C_i,
\operatorname{clip}(\rho_i,1-\epsilon,1+\epsilon)\widehat C_i\right)\right].
```

### Mode 1: `soft_advantage_fresh_forward`

Use `C=A_{theta,phi}`. At every rollout state, independently draw
`hat y_i` from the current reverse kernel without reparameterization and add

```math
L_{\mathrm{fwd}}^{\mathrm{fresh}}
=-\frac{\alpha}{s_A}\mathbb E
\left[\log p_\phi(x_i\mid\operatorname{sg}(\hat y_i),s_i)\right].
```

There is no PPO mask or action importance ratio in this correction. Sampling
without reparameterization ensures that the term supplies only the direct
destination-kernel derivative; the reverse-distribution effect of the current
path cost is already represented in the stopped PPO advantage.

### Mode 2: `soft_advantage_clipped_forward`

Again use `C=A_{theta,phi}`. For the stored rollout action, define

```math
m_i=\mathbf 1\left\{
\rho_i\widehat A_i\le
\operatorname{clip}(\rho_i,1-\epsilon,1+\epsilon)\widehat A_i
\right\}.
```

The direct forward correction is

```math
L_{\mathrm{fwd}}^{\mathrm{clip}}
=-\frac{\alpha}{s_A}\mathbb E_{\mathrm{old}}
\left[\operatorname{sg}(\rho_i)m_i
\log p_\phi(x_i\mid y_i,s_i)\right].
```

Stopping `rho_i` prevents a second reverse score term. The mask couples the
stored forward update to PPO's active reverse branch.

### Mode 3: `separate_path_loss`

Use `C=B` and draw a fresh reparameterized transition from the current reverse
kernel. Add

```math
L_{\mathrm{ent}}^{\mathrm{fresh}}
=\frac{\alpha}{s_B}\mathbb E
\left[\log q_\theta(\hat y_i\mid z_i)
-\log p_\phi(x_i\mid\hat y_i,s_i)\right].
```

This complete path loss differentiates through both kernels and therefore must
not be combined with either forward correction.

At the rollout parameters, the three modes estimate the same population
gradient. They differ after the first minibatch update: Mode 1 uses an
unmasked current-policy forward correction, Mode 2 uses a clipping-aware
rollout correction, and Mode 3 optimizes the complete fresh path loss outside
the clipped advantage.

The independent forward-kernel trust region described in the
[common notes](README.md#forward-kernel-trust-region) may additionally gate
gradients entering through `p_phi`. When
`scale_entropy_loss_by_advantage_std=true`, the selected explicit correction
is divided by the same detached standard deviation as the PPO advantage. The
denominator is one when standard-deviation normalization is disabled.

## Optional analytic KL constraint

DA-MDP:PPO can additionally constrain the current reverse kernel against the
rollout snapshot:

```yaml
algorithm:
  update_kl_lagrangian: true
  kl_bound: 0.04
  kl_scope: chain
```

For the default forward direction and chain scope,

```math
D_{\mathrm{chain}}
=K\,\mathbb E_i\left[
D_{\mathrm{KL}}\left(q_{\mathrm{old},i}\Vert q_{\theta,i}\right)
\right].
```

The actor receives `alpha_kl.detach() * D_chain`, and the exact positive
Lagrange multiplier update is

```math
L_{\lambda}
=\lambda\,\operatorname{sg}(\epsilon_{\mathrm{KL}}-D_{\mathrm{chain}}),
\qquad \lambda=\exp(\xi).
```

Both `local` and `chain` scopes are available. The constraint is disabled by
default. Like the temperature parameter, `log_alpha_kl` is optimized by its
own learning-rate group in the shared Adam optimizer.

When `use_log_dual_loss: true`, the KL multiplier instead uses the same
non-vanishing log-coordinate update as the temperature:

```math
L_\xi
=\xi\,\operatorname{sg}(\epsilon_{\mathrm{KL}}-D_{\mathrm{chain}}),
\qquad \lambda=\exp(\xi).
```

Thus the gradient with respect to `xi` is the unscaled KL constraint
violation. The positive multiplier used by the actor remains `exp(xi)`.

DA-MDP:PPO uses automatic temperature tuning by default. It uses

```math
L_\alpha
=
\alpha\,
\operatorname{sg}\left(
\widehat H_{\mathrm{lower}}-H_{\mathrm{target}}
\right),
\qquad
\widehat H_{\mathrm{lower}}=H[p_0]-K\,\mathbb E[\ell_{\theta,\phi}],
```

where `target_entropy_factor` is a signed per-policy-coordinate factor.
`null` selects the automatic factor `-8`, giving the path target `-8 d_a C`
for action-chunk length `C`. The legacy `target_entropy` field is an absolute
path target. The lower bound uses the run prior, while the resolved target
uses the fixed reference prior selected by `target_entropy_prior_std`, which
defaults to `3.0`. See the
[shared convention](README.md#signed-entropy-target-convention).

For every actor-loss mode, the temperature estimator draws an independent
transition from the current reverse policy at each sampled rollout state and
evaluates the current path log-ratio on that transition. In particular, Mode
2 does not reuse its stored rollout action for the entropy constraint. The
fresh entropy sample is neither importance-weighted nor PPO-masked, and the
entropy estimate is detached from the actor parameters before the dual
update.

The benchmark preset and an ordinary `DAMDPPPO` construction use the
non-vanishing log-coordinate update for every enabled positive dual:

```yaml
algorithm:
  update_entropy_lagrangian: true
  use_log_dual_loss: true
```

`use_log_temperature_dual_loss: true` remains a backward-compatible alias.
Despite its historical name, it also selects the log-coordinate update for
the optional KL multiplier when `update_kl_lagrangian: true`.
Fixed-temperature ablations remain available by setting
`update_entropy_lagrangian: false`; explicitly setting
`use_log_dual_loss: false` restores the exponentially scaled dual update.

Writing `alpha=exp(rho)`, this replaces only the dual loss by

```math
L_\rho
=\rho\,\operatorname{sg}\left(
\widehat H_{\mathrm{lower}}-H_{\mathrm{target}}
\right).
```

Its gradient with respect to `rho` is the unscaled constraint violation. It
can be interpreted as a multiplicative mirror-style update of the positive
temperature, but it is not the Euclidean gradient of `alpha * gap` through
`alpha=exp(rho)`. The implementation continues to optimize `rho` with the
temperature parameter group in the shared Adam optimizer, so more precisely
it is an Adam-preconditioned update in log coordinates.

## Critic presets

The executable-DMERL/code benchmark preset uses HL-Gauss categorical
regression. For bin width `Delta` and target smoothing
`sigma_HL=0.75 Delta`,

```math
L_V^{HL}
=-\mathbb E_i\sum_j
m_j(y_i^V)\log\operatorname{softmax}(h_\psi(z_i))_j.
```

The decoded value is

```math
V_\psi(z_i)
=\sum_j c_j\operatorname{softmax}(h_\psi(z_i))_j.
```

The paper preset uses

```math
L_V^{MSE}
={1\over2}\mathbb E_i(V_\psi(z_i)-y_i^V)^2.
```

The optional PPO-clipped scalar preset uses

```math
V_{\mathrm{clip}}
=V_{\mathrm{old}}+
\operatorname{clip}(V_\psi-V_{\mathrm{old}},-\epsilon_v,\epsilon_v),
```

```math
L_V^{clip}
={1\over2}\mathbb E_i
\max\left[
(V_\psi-y_i^V)^2,\,
(V_{\mathrm{clip}}-y_i^V)^2
\right].
```

Thus the three explicit choices are:

- `hl_gauss`: executable-code/benchmark reproduction;
- `mse`: paper-style scalar critic;
- `clipped_mse`: scalar PPO-clipped ablation.

HL-Gauss uses a categorical critic head; both MSE losses require a scalar
head.

## Corrected critic auxiliaries

The code/benchmark HL-Gauss preset also enables the corrected auxiliary heads.
Let `h_{\bar\psi}^{+}` be the feature produced for the immediate serialized
successor by the frozen rollout critic. For a Q critic this feature is
evaluated with the stored successor action; for DA-PPO it comes from the value
critic. Define

```math
v_i
=
\mathbf 1[\text{an immediate successor row exists and no episode boundary}],
\qquad
f_i^h=v_i\,\mathbf 1[i=K-1],
\qquad
f_i^r=\mathbf 1[i=K-1].
```

The environment-feature head needs a valid serialized successor and is trained
only with `f_i^h`:

```math
\mathcal E_{\mathrm{env\text{-}feat}}
=
{1\over 2\sum_i f_i^h}
\sum_i f_i^h\,
{1\over d_h}
\left\|
\widehat h_i^{env}-\operatorname{sg}(h_{\bar\psi,i}^{+})
\right\|_2^2,
```

The reward head does not require a successor. It therefore trains on every
final diffusion row, including true terminals, timeouts, and the rollout tail:

```math
\mathcal E_r
=
{1\over 2\sum_i f_i^r}
\sum_i f_i^r
\left(
\widehat r_i-{r_i^{env}\over s_R}
\right)^2.
```

The diffusion-feature head predicts the immediate successor feature on every
valid augmented row:

```math
\mathcal E_{\mathrm{diff\text{-}feat}}
=
{1\over 2\sum_i v_i}
\sum_i v_i\,
{1\over d_h}
\left\|
\widehat h_i^{diff}-\operatorname{sg}(h_{\bar\psi,i}^{+})
\right\|_2^2.
```

Here `s_R=1` because diffusion-augmented reward normalization is disabled.
Empty masked reductions contribute zero. The implemented combination is

```math
\mathcal L_{\mathrm{env}}
=
{1\over2}
\left(
w_h\mathcal E_{\mathrm{env\text{-}feat}}
+w_r\mathcal E_r
\right),
```

```math
\mathcal L_{\mathrm{aux}}
=
\alpha_{\mathrm{aux}}\mathcal L_{\mathrm{env}}
+(1-\alpha_{\mathrm{aux}})
w_d\mathcal E_{\mathrm{diff\text{-}feat}},
\qquad
\mathcal L_{\mathrm{critic}}
=
\mathcal L_V
+c_{\mathrm{aux}}\mathcal L_{\mathrm{aux}}.
```

The target is never produced by the critic currently being optimized, and the
diffusion target is row `i+1`, not an already-successor feature shifted a
second time. The same auxiliary implementation is available to the Q-critic
methods when their heads and coefficient are enabled.
