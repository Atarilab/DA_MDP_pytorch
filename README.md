# DA-MDP PyTorch

Diffusion policies for maximum-entropy reinforcement learning: **DA:PPO,
DA:REPPO, and DA:WPO**, with a shared PyTorch training loop.
[Paper](https://arxiv.org/abs/2512.02019) · [Multimodal demos and configs](docs/demos.md) ·
[Checkpoints](https://github.com/Atarilab/DA_MDP_pytorch/releases/tag/v0.1.0)

For talks and posters: [repository QR code (SVG)](docs/assets/repository-qr.svg)
or [PNG](docs/assets/repository-qr.png).

## Install the environment

The tested setup is **Linux, Python 3.12, and PyTorch 2.9.1**. The small built-in
environments run on CPU. The robotics demos require an NVIDIA GPU and a driver
compatible with the locked CUDA 12.8 PyTorch wheels.

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/):

   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

   Open a new terminal if `uv` is not yet on your `PATH`.

2. Clone the repository and create the locked environment:

   ```bash
   git clone https://github.com/Atarilab/DA_MDP_pytorch.git
   cd DA_MDP_pytorch
   uv sync --locked
   ```

   `uv` installs Python 3.12 if needed and creates `.venv`. Use `uv run` for
   commands below; activating the environment manually is unnecessary.

3. Run a small CPU training check:

   ```bash
   uv run --locked python examples/train.py \
     --env turning_double_well --algo da_mdp_ppo \
     --device cpu --num-envs 8 --max-iters 1 --log-dir none
   ```

   This checks sampling and an optimizer update; one iteration is not a
   converged policy.

### Robotics dependencies

For **StackCube and PushT**, install the ManiSkill extra:

```bash
uv sync --locked --extra maniskill3
uv run --locked --extra maniskill3 python -c \
  "import torch, mani_skill; print('CUDA available:', torch.cuda.is_available())"
```

The demo commands require `CUDA available: True`. ManiSkill/SAPIEN uses Vulkan
for rendering; use a working NVIDIA driver with Vulkan support, including on
headless machines. The first GPU simulation can download SAPIEN's PhysX GPU
library. See [ManiSkill installation](https://maniskill.readthedocs.io/en/latest/user_guide/getting_started/installation.html)
for driver and renderer setup.

For **MuJoCo Playground**, use:

```bash
uv sync --locked --extra mujoco-playground
uv run --locked --extra mujoco-playground python examples/train.py \
  --config config/smoke/mujoco_playground_pendulum_swingup_da_mdp_ppo.yaml \
  --device cuda:0 --max-iters 1
```

The learner is PyTorch; this optional simulator uses JAX/MJX/Warp. For both
simulator backends, pass both extras to `uv sync` and `uv run`.

For **IsaacLab**, first install its supported environment using the
[IsaacLab instructions](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html),
then run `python -m pip install -e .` with that environment's Python. Run
`python examples/train.py --config config/smoke/isaaclab_ant_da_mdp_ppo.yaml
--device cuda:0 --max-iters 1` inside that environment. Its dependency versions
are managed by IsaacLab rather than this repository's `uv.lock`.

## Multimodal behavior

Both examples use **one DA:REPPO policy and the same initial environment state**.
Changing the diffusion-prior sample produces different successful strategies.

| StackCube: two stacking orders | PushT: two rotation directions |
|:---:|:---:|
| ![DA:REPPO stacks blue on red and red on blue](docs/assets/stackcube.gif) | ![DA:REPPO rotates the T clockwise and counter-clockwise](docs/assets/pusht.gif) |
| [Checkpoint-matched config](config/demos/stackcube_da_reppo.yaml) | [Checkpoint-matched config](config/demos/pusht_da_reppo.yaml) |

These are selected successful rollouts illustrating distinct modes. They are
not aggregate success-rate measurements. Both GIFs were replayed from the
released checkpoints using this public implementation.

**[Replay the demos](docs/demos.md)** for checkpoint downloads, exact commands,
policy seeds, sampler settings, and GIF generation. Checkpoints are release
assets; no training is needed to replay them.

## Where to find working configurations

| Purpose | Location |
|---|---|
| Reproduce the GIF policies | [`config/demos/`](config/demos/) — exact model/environment settings, full training budgets |
| Recommended StackCube training | [`config/benchmark/validated/`](config/benchmark/validated/README.md) — evaluated presets; start with γ = 0.9 |
| Multimodal Agent / Turning Double Well | [`turning_double_well_protocol.yaml`](config/benchmark/turning_double_well_protocol.yaml) and the method configs it lists |
| Check a simulator installation | [`config/smoke/`](config/smoke/) — short construction/training checks |
| Algorithm settings and equations | [`config/algo/diffusion/`](config/algo/diffusion/README.md) |

The validated StackCube γ = 0.9 preset recorded **97.7% fixed-test success over
256 episodes**, at training seed 1 and source revision `a2bdfba`. The StackCube
GIF uses a separate γ = 0.8 checkpoint to illustrate both modes; that 97.7%
number does not describe the GIF checkpoint. See [demo provenance](docs/demos.md).

Other files in `config/benchmark/` are research presets; their presence does
not imply a completed or validated run. The indexed configurations above are
the starting points for the demonstrations.

### Train a demo policy

```bash
uv run --locked --extra maniskill3 python examples/train.py \
  --config config/demos/stackcube_da_reppo.yaml \
  --device cuda:0 --output-dir outputs/stackcube
```

For PushT, use `config/demos/pusht_da_reppo.yaml`. These are full GPU runs:
50,069,504 environment interactions for StackCube and 200,278,016 for PushT.
They use 1,024 environments; adjust this for available GPU memory, recognizing
that it changes the training batch size and optimization behavior.

Demo configs log locally with TensorBoard, so a W&B account is unnecessary:

```bash
uv run --locked tensorboard --logdir outputs
```

For a short installation check, append `--num-envs 8 --num-mini-batches 1
--max-iters 1`. Remove those overrides for the documented training budget.
To use W&B, set `runner.logger: wandb` and your `runner.wandb_project` in a copy
of the config. Some older research presets already select W&B.

### Algorithms

`examples/train.py` accepts `--algo da_mdp_ppo`, `da_mdp_reppo`, or `da_mdp_wpo`
when selecting a default config. Conventional `ppo` and `reppo` baselines,
and the action-space `dmerl_maxent_wpo` reference are also included.
An explicit `--config` selects the algorithm through `runner.algorithm.class_name`.

DA-MDP treats the diffusion denoising steps as decisions in an augmented MDP.
The implementation supports action chunking and sampling diffusion timesteps
during updates. See the [algorithm documentation](config/algo/diffusion/README.md)
for the loss, score guidance, learned coefficients, and memory-related options.

## Development and validation

```bash
uv run --locked pytest -q
uv run --locked ruff check --select E4,E7,E9,F rsl_rl examples tools tests
```

The initial release was checked with a fresh locked installation, the CPU
training example, and GPU replay of both released demo checkpoints. See
[validation details](docs/demos.md#validation).

## Paper and attribution

Please cite the [DA-MDP paper](https://arxiv.org/abs/2512.02019):

```bibtex
@article{sanokowski2025diffusionaugmented,
  title={Diffusion-Augmented Markov Decision Processes for Maximum Entropy Reinforcement Learning},
  author={Sanokowski, Sebastian and Patil, Kaustubh},
  journal={arXiv preprint arXiv:2512.02019},
  year={2025}
}
```

The shared training core derives from [RSL-RL](https://github.com/leggedrobotics/rsl_rl).
Its BSD-3-Clause license, source copyright notices, and
[upstream contributor list](docs/UPSTREAM_CONTRIBUTORS.md) are retained.
Please also acknowledge [RSL-RL: A Learning Library for Robotics Research](https://arxiv.org/abs/2509.10771)
when using this training infrastructure. Third-party license notices are in
[`licenses/`](licenses/).
