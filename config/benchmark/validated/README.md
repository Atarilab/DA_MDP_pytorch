# Validated benchmark configurations

These files preserve configurations that have completed full benchmark runs
and passed fixed-seed evaluation. Treat them as canonical references: create a
new configuration for ablations instead of silently changing these files.

## StackCube symmetric DA:RePPO

The two canonical StackCube configurations are:

- `maniskill3_stackcube_symmetric_da_mdp_reppo_local_current_q_g09.yaml`
- `maniskill3_stackcube_symmetric_da_mdp_reppo_local_current_q_g08.yaml`

Shared behavior:

- both stacking orders are valid (`sample_stacking_order: false`);
- local-current-Q guidance (`use_target_score_guidance: true`);
- no action chunking;
- 1024 environments, 128 rollout steps, 64 mini-batches;
- 50,069,504 physical environment interactions;
- target entropy factor `-4` and KL bound `0.08`;
- success-boundary bootstrapping enabled;
- three-layer 512-wide residual LayerNorm actor.

Validated at source revision `a2bdfba` with seed 1:

| Gamma | Critic support | Final-10 training success | Fixed-test success (256 episodes) | Fixed-test return |
|---:|---:|---:|---:|---:|
| 0.9 | [-10, 15] | 93.1% | 97.7% | 12.68 |
| 0.8 | [-10, 10] | 90.7% | 72.3% | 14.39 |

The larger return for gamma 0.8 does not imply better task performance:
unsuccessful episodes run longer and accumulate more dense reward. Gamma 0.9
is the recommended configuration based on fixed-test success.
