# Configuration provenance

Every maintained training YAML is self-contained: task, model, losses, budget,
and local logging are specified without a launch manifest. `--seed` changes the
training seed; `--task-id` selects a MuJoCo Playground task. Changing batch sizes
or diffusion depth can change the experiment, so the G1 depth variants are
provided explicitly.

## Manipulation experiments

These settings correspond to the paper's **StackCube: Task, Training, and
Matched-State Evaluation**, **PushT Orientation-Sweep Multimodality Experiment**,
and **Manipulation Learning Curves** experiments in the current manuscript.
The [paper](https://arxiv.org/abs/2512.02019) describes the algorithms; availability
of these experiment sections depends on the manuscript revision.

| Configuration | Physical interactions | Evidence |
|---|---:|---|
| [StackCube DA:PPO](../config/maniskill/stackcube/da_ppo.yaml) | 300,154,880 | Three paper training seeds |
| [StackCube DA:REPPO](../config/maniskill/stackcube/da_reppo.yaml) | 100,139,008 | Three paper training seeds |
| [StackCube DA:REPPO, chunk 4](../config/maniskill/stackcube/da_reppo_chunk4.yaml) | 250,085,376 | Three paper training seeds |
| [StackCube DA:WPO](../config/maniskill/stackcube/da_wpo.yaml) | 250,085,376 | Three paper training seeds |
| [PushT DA:REPPO](../config/maniskill/pusht/da_reppo.yaml) | 250,347,520 | Three paper training seeds |
| [PushT DA:PPO](../config/maniskill/pusht/da_ppo.yaml) | 200,278,016 | Experimental preset; no learning result |
| [PushT DA:WPO](../config/maniskill/pusht/da_wpo.yaml) | 200,278,016 | Experimental preset; no learning result |

Paper runs used seeds 1–3 and the final checkpoint at each stated budget. Budgets
are method-specific; these experiments do not compare equal-budget sample
efficiency. Public YAML files start from scratch for the complete budget.
Historical runs included continuation stages.

StackCube uses balanced 85-dimensional state observations, pooled normalization
of the two objects, and permutation-invariant actor and critic encoders. The
training horizon is 50 physical steps; success resets the episode and bootstraps
from its final observation. PPO uses entropy factor −3 with reference standard
deviation 2.5. WPO uses learning rate 0.0006, entropy factor −10, and KL bound
0.04. Chunked REPPO retains the 768-wide model, 32 policy steps per rollout,
16 epochs, and 16 minibatches.

PushT uses randomized block and goal positions and orientations, a 100-step
training horizon, and success bootstrapping. The REPPO preset retains the
512-wide model, entropy factor −4, and the paper's optimizer settings. PPO/WPO
presets are separate comparisons and must not be cited as successful paper runs.

## MuJoCo and G1

The three [generic MuJoCo configurations](../config/mujoco/) default to
`PendulumSwingup` and use the bundled Playground adapter. They are PyTorch
reference presets. The paper's main twelve-task continuous-control curves were
produced by the JAX implementation; architecture, discount, temperature, and
critic settings differ from these presets.

The nine [G1 configurations](../config/mujoco/g1/) preserve the archived PyTorch
locomotion settings for K=2, 4, and 8:

- DA:REPPO: 50,069,504 interactions; paper seeds 1–7.
- DA:PPO: 200,015,872 interactions; paper seeds 1–8. This experiment uses the
  clipped-forward soft-advantage variant, retained in the YAML.
- DA:WPO: 80,084,992 interactions; the YAMLs retain the archived seed-5 settings.
  Paper seeds 2–6 used this budget; seed 1 continued from 50M to 100M. The
  69,074,944-step common endpoint in the learning-curve comparison is a plotting
  cutoff, not the training budget.

## Changes since the recorded experiments

Current code fixes auxiliary prediction targets at environment boundaries and
preserves training runtime state when saving and resuming. Checkpoints include
optimizer state, random generators, environment state when the adapter supports
it, and rollout bookkeeping. Loading an older checkpoint can require an episode
reset and emits a warning. MuJoCo Playground currently resumes model and optimizer
state with an episode reset; its adapter does not serialize simulator runtime.
ManiSkill restores its exposed state, but PhysX contact/solver caches are not
available, so contact dynamics need not be bitwise identical after a resume.
These fixes and uninterrupted versus staged training
can change new learning curves; matching hyperparameters does not imply
bit-identical reproduction of historical checkpoints.

The released GIF policies are older, separate REPPO checkpoints. Their original
weights and matching [demo configurations](demos.md) remain available. In
particular, legacy 88-dimensional StackCube checkpoints cannot be resumed with
the new 85-dimensional training representation.

## Evaluation

Use a resolved training configuration with its matching checkpoint.
`examples/evaluate.py` evaluates seeded episodes. For G1, the paper uses the
prior mean and every reverse Gaussian's conditional mean, 128 first episodes,
a 1,000-step horizon, environment seed 10,000, and policy seed 20,000:

```bash
python examples/evaluate.py --config config/mujoco/g1/da_reppo_k8.yaml \
  --checkpoint outputs/g1/model_final.pt --device cuda:0 \
  --num-envs 128 --num-episodes 128 --episode-length 1000 \
  --eval-sampling gaussian_mean --use-prior-mean \
  --seed 10000 --policy-seed 20000 --output outputs/g1/evaluation.json
```

Replace `model_final.pt` with the saved checkpoint filename. ODE evaluation with
a sampled prior is a different sampler and is used for diffusion manipulation
results. The fixed-state manipulation evaluator runs the full physical horizon
without resetting or freezing after success: 100 steps for StackCube and 200 for
PushT. Strict StackCube success requires geometric stacking, release, and a
stationary upper cube; height alone is insufficient.

The paper averages repeated rollouts within each initial configuration before
averaging over configurations and training seeds. For two successful modes,
with conditional proportion q, H = −q log₂(q) − (1−q) log₂(1−q), and the reported
success-weighted diversity is pH. If no trajectory succeeds, pH is zero and H is
undefined. A single fixed-state evaluation cannot reproduce an IID aggregate or
an orientation/spatial sweep. Legacy height-only statistics in evaluator output
are explicitly marked and should not be used as strict-success measurements.
