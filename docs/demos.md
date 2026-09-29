# Reproduce the multimodal demos

Install the `maniskill3` extra as described in the [README](../README.md).
Run these commands from the repository root on a Linux NVIDIA GPU machine.

## Download checkpoints

```bash
uv run --locked --extra maniskill3 python tools/download_demo_checkpoints.py
```

This downloads the two [v0.1.0 release assets](https://github.com/Atarilab/DA_MDP_pytorch/releases/tag/v0.1.0)
into `checkpoints/` and verifies their SHA-256 hashes against
[`assets/demos.json`](assets/demos.json). Use `--demo stackcube` or `--demo pusht`
to download only one. The files total about 68 MB.

## StackCube: both stacking orders

```bash
uv run --locked --extra maniskill3 python examples/replay_multimodal.py \
  --config config/demos/stackcube_da_reppo.yaml \
  --checkpoint checkpoints/stackcube_da_reppo.pt \
  --task-id StackCubeSymmetricTest-v1 --sampler ode \
  --policy-seeds 20000 20005 --output-prefix outputs/demos/stackcube
```

Both rollouts start from environment seed 10000. Policy seed 20000 stacks blue
on red; seed 20005 stacks red on blue. The renderer neutralizes the
nearest-cube observation feature at exact distance ties, using the mean of
the two relative cube positions. This is the same symmetry convention as the
recorded demonstration. Other observations and the environment dynamics are
preserved.

## PushT: clockwise and counter-clockwise

```bash
uv run --locked --extra maniskill3 python examples/replay_multimodal.py \
  --config config/demos/pusht_da_reppo.yaml \
  --checkpoint checkpoints/pusht_da_reppo.pt \
  --task-id PushTSymmetricTest-v1 --test-block-yaw-degrees 192 \
  --sampler ode --policy-seeds 20001 20000 \
  --output-prefix outputs/demos/pusht
```

Both rollouts start from environment seed 10000 with block yaw 192°. Policy
seed 20001 produces a clockwise success at step 96; seed 20000 produces a
counter-clockwise success at step 46 in the verified setup.

## Outputs and GIFs

Each command writes a labeled `_grid.mp4`, a superimposed `_overlay.mp4`, a
final-frame PNG, and a JSON file containing seeds, success, mode, and timing.
The renderer holds the first successful frame to align videos of different
lengths. It does not show a reset as if it were part of the same trajectory.

To produce the README GIFs:

```bash
uv run --locked --extra maniskill3 python tools/make_demo_gif.py \
  outputs/demos/stackcube_grid.mp4 outputs/demos/stackcube.gif
uv run --locked --extra maniskill3 python tools/make_demo_gif.py \
  outputs/demos/pusht_grid.mp4 outputs/demos/pusht.gif
```

The conversion uses the FFmpeg binary supplied by `imageio-ffmpeg`; no system
FFmpeg installation is needed. The default is 10 fps with no time acceleration.

The GIFs select two successful samples to show distinct behaviors. To inspect
unfiltered consecutive samples, omit `--policy-seeds` and use
`--policy-seed-start 20000 --num-samples 8`. A demonstration pair is not a
success-rate estimate.

## Configs and provenance

| Setting | StackCube GIF | PushT GIF |
|---|---|---|
| Algorithm | DA:REPPO | DA:REPPO |
| Config | [`stackcube_da_reppo.yaml`](../config/demos/stackcube_da_reppo.yaml) | [`pusht_da_reppo.yaml`](../config/demos/pusht_da_reppo.yaml) |
| Training task | `StackCubeSymmetricTrain-v1` | `PushTTruDiTrain-v1` |
| Training seed | 1 | 1 |
| Environment interactions | 50,069,504 | 200,278,016 |
| Gamma | 0.8 | 0.9 |
| Diffusion steps / action chunk size | 8 / 1 | 8 / 1 |
| Demo sampler | Probability-flow ODE | Probability-flow ODE |
| Initial diffusion latent | Sampled Gaussian prior | Sampled Gaussian prior |

The ODE evolves each sampled initial latent deterministically. Different prior
samples still produce different actions. `gaussian_mean`, `ode`, and `sde`
are different samplers; use the explicit `ode` flag above for these demos.

The released config files preserve each checkpoint's model and environment
settings, including the legacy `dime_cosine` schedule name supported by the
implementation. Logging uses TensorBoard and training limits cover the full
run. The original PushT checkpoint was trained in 16 continuation stages;
its saved config contained only the final 12,451,840-step segment. The public
preset restores the full 200,278,016-step budget. These presets allow training
from scratch; they do not promise bit-identical checkpoints across code
revisions, hardware, or staged versus uninterrupted execution.

For a recommended StackCube training baseline, use the separate
[validated γ = 0.9 preset](../config/benchmark/validated/maniskill3_stackcube_symmetric_da_mdp_reppo_local_current_q_g09.yaml).
Its recorded 97.7% success over 256 episodes belongs to that preset and test
protocol, not to the selected γ = 0.8 GIF checkpoint.

Checkpoint checksums, policy seeds, and original continuation limits are in
[`assets/demos.json`](assets/demos.json). No JAX-produced behavior videos are
presented as results of this PyTorch implementation.

## Validation

The initial `v0.1.0` public export is based on source revision
`0e07fefbeb5ceed656e740dfdb971b17f9c341b1`. Checks use Python 3.12.13,
PyTorch 2.9.1, ManiSkill 3.0.1, and an NVIDIA RTX 4060 Laptop GPU:

- Fresh `uv sync --locked --extra maniskill3` installation.
- 476 tests passed; 3 skipped; 33 subtests passed.
- CPU Turning Double Well sampling and one optimizer update.
- GPU checkpoint replay of both selected modes for each robotics task.
- One GPU training update with each demo config using 8 environments.
- Ruff checks for imports, undefined names, and Python syntax errors.

Existing training results are reported with their original seeds and budgets;
this release validation replays the checkpoints rather than retraining the
full 50M/200M experiments.


### Main branch update — 2026-09-14

The current training implementation is synchronized with source revision
`6bd26d5469f24252ddacc4f4ea3040a1adf085ae`, with the public algorithm set
restricted to the methods listed in the repository README. This update adds
independently learned forward diffusion coefficients, additional G1 PPO/WPO
presets, and StackCube observation, entropy, and epoch ablations. Historical
Humanoid presets preserve their original architecture and entropy settings
under `config/benchmark/historical/`.

Validation for this update:

- 474 tests and 33 subtests passed.
- CPU Turning Double Well sampling and one optimizer update for DA:PPO,
  DA:RePPO, and DA:WPO.
- Both published checkpoints passed checksum verification, loaded into the
  updated implementation, and completed one GPU environment step with finite
  actions and rewards.
- Shared and independently learned coefficient configurations produced exactly
  matching model state, reverse/forward kernel parameters, and probability-flow
  ODE outputs in the development and public implementations.
- Ruff import, undefined-name, and syntax checks passed.

The checkpoint files, demo configurations, GIFs, and original replay provenance
remain those of `v0.1.0`; the update checks above do not replace the original
full replay measurements.
