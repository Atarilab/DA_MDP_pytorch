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

The released config files preserve each checkpoint's architecture and environment
settings, including the legacy `dime_cosine` schedule name. StackCube uses the
older 88-dimensional observations; the current training presets use a balanced
85-dimensional layout and a permutation-invariant encoder. The demo loader
explicitly selects legacy checkpoint evaluation. Use these two demo YAML files
for replay, and the [maintained configurations](configurations.md) for training.

The PushT demo checkpoint was trained in continuation stages totaling
200,278,016 interactions; StackCube received 50,069,504. These are separate
checkpoints from the later paper manipulation runs.

Checkpoint checksums, policy seeds, and original continuation limits are in
[`assets/demos.json`](assets/demos.json). No JAX-produced behavior videos are
presented as results of this PyTorch implementation.

## Compatibility

The checkpoint files, checksums, GIFs, seeds, and original replay settings remain
those of `v0.1.0`. The tag preserves a compatible source snapshot. Current release
checks are documented in [validation.md](validation.md); they do not replace
full training or turn selected successful trajectories into aggregate results.
