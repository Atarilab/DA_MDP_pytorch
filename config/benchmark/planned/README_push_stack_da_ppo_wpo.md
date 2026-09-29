# Planned PushT and StackCube DA:PPO / DA:WPO comparison

These four configurations were reviewed and approved for launch on 2026-09-08.

| Task | Method | Physical interactions | Horizon | Gamma | Critic support |
|---|---:|---:|---:|---:|---:|
| PushTTruDiTrain-v1 | DA:WPO | 200,278,016 | 100 | 0.9 | [-10, 15] |
| PushTTruDiTrain-v1 | DA:PPO | 200,278,016 | 100 | 0.9 | [-10, 15] |
| StackCubeSymmetricTrain-v1 | DA:WPO | 50,069,504 | 50 | 0.8 | [-10, 10] |
| StackCubeSymmetricTrain-v1 | DA:PPO | 50,069,504 | 50 | 0.8 | [-10, 10] |

## Controlled settings

- 1,024 GPU-vectorized environments and 128 physical policy steps per rollout.
- No action chunking.
- Eight diffusion steps, Gaussian prior standard deviation 2.5, released cosine schedule.
- Width-512 residual LayerNorm actor and width-512 critic.
- Eight learning epochs, 64 minibatches, network and dual learning rates 3e-4.
- Initial temperature 0.01; target-entropy factor -6 for DA:WPO and -4 for
  DA:PPO.
- The finalized Markov observations, normalized dense rewards, fixed horizons,
  and `bootstrap_on_success: true` used by the reported DA:RePPO runs.
- StackCube accepts both stacking orders without a sampled goal label.
- W&B project: `da_mdp_maniskill3_push_stack_ppo_wpo`.

## Method-specific settings

DA:WPO uses `DiffusionActorQ`, chain-KL bound 0.08 with its KL dual, and
`guidance_mode: local_forward_current_q`. WPO requires endpoint-specific eta
parameters, so it uses `learn_eta: true`, `per_step_eta: true`, and
`reuse_terminal_diffusion_coefficient: false`; Gaussian Fisher
preconditioning remains disabled. Its target-entropy factor is -6.

DA:PPO uses `DiffusionActorCritic`, clipping 0.2, value-loss coefficient 0.5,
and `entropy_actor_loss_mode: soft_advantage_fresh_forward`. Its entropy
temperature is adaptive with target-entropy factor -4, while the additional
KL dual is disabled so the PPO
clipped objective remains the policy trust-region mechanism. The configured
KL bound is retained for diagnostics.

## Launch plan after approval

Before the full campaign, run one short PushT DA:WPO probe and one short
StackCube DA:PPO probe on the selected cluster. Measure GPU utilization,
memory, throughput, CPU use, and wall time, then decide whether compatible
independent runs should share an accelerator. Submit all four only after the
layout is validated. Evaluate final checkpoints using the same fixed-reset ODE
protocol and mode classifiers as the DA:RePPO experiments.
