# DA-MDP:WPO

`DAMDPWPO` implements Eq. (11) of arXiv:2512.02019 without historical-policy
momentum.

The executable update evaluates the objective at samples from the current
reverse kernel,

```math
y\sim q_\theta(\cdot\mid z),
```

the paper objective is

```math
L_{\mathrm{DA\text{-}WPO}}
=
{\alpha\over2}
\mathbb E
\left\|
\nabla_y
\left[
\log q_\theta(y\mid z)
-\log p_\phi(x_i\mid y_i,s,i+1)
-{Q_{\bar\psi}(z,y)\over\alpha}
\right]
\right\|^2.
```

Define the action-space residual

```math
r_{\mathrm{paper}}
=
\alpha\left(
\nabla_y\log q_\theta
-\nabla_y\log p_\phi
\right)
-\nabla_yQ_{\bar\psi}.
```

The implementation uses the gradient-equivalent first-order surrogate

```math
L_{\mathrm{sur}}
=
\mathbb E
\left[
\operatorname{sg}(r_{\mathrm{paper}})^\top
\nabla_y(\log q_\theta-\log p_\phi)
\right].
```

Its parameter gradient equals the gradient of the square-residual objective
when the score-location samples, critic, and dual variables are frozen. This
form avoids accidentally differentiating through the target residual.

## Current-policy score locations

DA-MDP:WPO follows the executable update and samples the current reverse
kernel:

```math
y\sim q_\theta(\cdot\mid z).
```

The sampled `y` is detached before computing action-space scores, so it
chooses score-matching locations but is not a reparameterization-gradient
path. `actor_sampling_policy` has been removed; rollout-policy sampling is not
an available WPO objective.

The analytic forward consecutive-policy KL is

```math
D_{\mathrm{KL}}(q_{\mathrm{roll}}\|q_\theta).
```

It is independent of the current-policy distribution used to draw WPO score
locations. It does not use Monte Carlo samples. The local conditionals can be
summed to a chain KL, and `actor_kl_clip_mode` selects the value-only,
full-penalty, or REPPO-clipped form described in the
[common notes](README.md#consecutive-policy-kl).

The baseline applies no additional Fisher preconditioner. The optional
`gaussian_fisher_preconditioning` variant transforms only the primary WPO
score gradient. It can therefore be combined with either actor KL trust
region: the KL actor gradient and both KL-dual gradients remain ordinary,
unpreconditioned gradients in the forward-kernel parameters.

Without Fisher preconditioning, the independent forward-kernel trust region
from the [common notes](README.md#forward-kernel-trust-region) gates the
destination-score path separately from the existing reverse-score trust
region.  Outside its bound, the tracked destination score is detached from the
primary WPO surrogate and the destination path receives only its analytic KL
gradient.

The entropy dual uses an independent current-policy sample,

```math
\widehat H_{\mathrm{lower}}
=H[p_0]-K\,\mathbb E_{y\sim q_\theta}[
\log q_\theta-\log p_\phi
],
\qquad
L_\alpha
=\alpha\,
\operatorname{sg}(
\widehat H_{\mathrm{lower}}-H_{\mathrm{target}}
).
```

`target_entropy_factor` is a signed per-policy-coordinate factor. It defaults
to `-8`, so the path target is `-8 d_a C` for action-chunk length `C`. The
legacy `target_entropy` field is an already-resolved absolute path target. The
lower bound uses the run prior, while the resolved target uses
`target_entropy_prior_std: 3.0` by default.

The critic is a Q function trained with augmented TD(lambda), as described in
[DA-MDP:MaxEntREPPO](reppo.md). It is optimized before the WPO actor in
every minibatch, after which its parameters are frozen for the score update.

## Detached Gaussian-Fisher preconditioning

For the Paper VP reverse kernel, componentwise,

```math
q_{\theta,k}(y\mid x,s)=\mathcal N(m,v),\qquad
\delta=\beta_k\Delta_k,\qquad v=\nu^2\delta,
```

```math
m=\left(1+{\delta\over2}\right)x+\nu^2\delta u_\theta,
\qquad
c={\partial m\over\partial\delta}={x\over2}+\nu^2u_\theta.
```

In the actor coordinates `(u, delta)`, the per-coordinate Gaussian Fisher and
its exact inverse are

```math
F=
\begin{pmatrix}
\nu^2\delta & c\\
c & {c^2\over\nu^2\delta}+{1\over2\delta^2}
\end{pmatrix},
```

```math
F^{-1}=
\begin{pmatrix}
{1\over\nu^2\delta}+{2c^2\over\nu^4}
&-{2\delta c\over\nu^2}\\
-{2\delta c\over\nu^2}&2\delta^2
\end{pmatrix}.
```

The executable-DMERL Langevin kernel uses the analogous `(u, eta)` Fisher.
With `b = grad log p0(x) + u`, its exact inverse is

```math
F^{-1}_{(u,\eta)}=
\begin{pmatrix}
{2\over\eta}+2b^2&-2\eta b\\
-2\eta b&2\eta^2
\end{pmatrix}.
```

If the diffusion coefficient is fixed, the implementation restricts the
coordinate system rather than inventing a coefficient gradient. This gives
`F_uu^-1 = 1/(nu^2 delta)` for VP and `F_uu^-1 = 2/eta` for Langevin.

For numerical stability, coefficients, variances, and Fisher diagonals are
floored before inversion. The Fisher is normalized as

```math
D=\operatorname{diag}(\sqrt{F_{11}},\sqrt{F_{22}}),\qquad
R=D^{-1}FD^{-1}=\begin{pmatrix}1&r\\r&1\end{pmatrix}.
```

After clipping `r` away from `+-1`, relative damping produces

```math
P=D^{-1}
\begin{pmatrix}1+\lambda&r\\r&1+\lambda\end{pmatrix}^{-1}
D^{-1}.
```

The inverse determinant has its own floor, and a uniform spectral rescaling
caps the largest eigenvalue without breaking symmetry or positive
definiteness. Defaults are:

```yaml
algorithm:
  # The validated control preset is the default; enable this only for a
  # deliberate Fisher-preconditioned comparison.
  gaussian_fisher_preconditioning: false
  fisher_delta_epsilon: 1.0e-6
  fisher_variance_epsilon: 1.0e-6
  fisher_diagonal_epsilon: 1.0e-8
  fisher_correlation_epsilon: 1.0e-5
  fisher_relative_damping: 1.0e-4
  fisher_determinant_epsilon: 1.0e-8
  fisher_max_preconditioner: 1.0e4
  actor_kl_clip_mode: clipped
  update_kl_lagrangian: true
```

Every entry of `P` is stop-gradient. A gradient-only proxy keeps the forward
kernel unchanged while replacing the local actor-coordinate VJP by `P g`.
It is used only for the primary WPO score loss. The critic, entropy dual,
analytic KL diagnostics, KL actor penalties, and KL duals are never evaluated
through the proxy.
