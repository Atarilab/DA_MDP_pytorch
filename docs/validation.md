# Release validation

## RSL-RL v5.5.2 integration (2026-11-02)

The vendored upstream core was synchronized to tag `v5.5.2`, commit
`11563319134f987f70fb034410496fe3cc7327a9`. The existing experiment implementations
remain available through the compatibility path described in
[RSL-RL integration](configurations.md#rsl-rl-integration).

Validation used Linux, Python 3.12.12, PyTorch 2.9.1, TensorDict 0.10.0, and the
locked dependencies:

- Before changes: 534 tests and 29 subtests passed, with six skips.
- Combined project and upstream suite: 792 tests and 29 subtests passed, with
  the same six skips. Six additional mixed-schema cases subsequently passed
  in the focused compatibility suite (17 tests). Upstream tests cover PPO,
  distillation, MLP/CNN/recurrent models, distributions, storage remainder
  handling, logging, exports, and distributed collectives using CPU/Gloo.
- Fresh training and old-checkpoint continuation were compared against an
  untouched snapshot of revision `18b8429`. DA:PPO, DA:REPPO, DA:WPO, PPO,
  REPPO, and action-space WPO matched **exactly** for parameters, optimizer
  state, environment tensors, and RNG state after two CPU updates. This used
  four TurningDoubleWell environments, three rollout steps, two diffusion
  steps where applicable, 16-wide networks, and one minibatch/epoch. The
  test environment exposed tensor and generator state for exact continuation.
- Both released demo checkpoints passed their published SHA-256 checksums,
  loaded with their checkpoint-matched configs, and produced finite CPU
  actions with SDE, ODE, and reverse-mean sampling. Observations used the saved
  normalizer means and original dimensions (PushT: 50; StackCube: 88).
- Native v5 ONNX exports passed graph validation for MLP, CNN, GRU, and LSTM.
  Exported actions and recurrent hidden states matched PyTorch using ONNX's
  reference evaluator. LSTM cell output was checked structurally because
  ONNX 1.20's reference evaluator does not implement that output.
- The documented native v5 training/inference example, Ruff error checks,
  `uv lock --check`, and wheel build passed. Twenty core source files match
  the upstream tag byte for byte; merged exports, environment extensions,
  and runner adaptations are documented separately.

Optional simulation dependencies were unavailable; the six baseline skips
remained. Robotics simulators and full learning campaigns were not rerun for this integration.
The exact CPU comparisons establish compatibility for those controlled
checks; they do not establish identical GPU trajectories or learning curves.

## v0.2.0 release

The v0.2.0 update was checked on Linux with Python 3.12, PyTorch 2.9.1,
ManiSkill 3.0.1, MuJoCo 3.9.0, and an NVIDIA RTX 4060 Laptop GPU (8 GiB).

- 562 tests and 29 subtests passed, including auxiliary targets at episode
  boundaries, StackCube permutation invariance, action chunking, evaluator
  semantics, atomic checkpoint writes, and exact optimizer continuation in a
  deterministic toy environment.
- Ruff import, undefined-name, and syntax checks passed.
- `uv lock --check` passed. The existing simulator environment was used for
  execution checks; this update did not repeat a fresh dependency installation.
- GPU training checks passed for DA:PPO, DA:REPPO, and DA:WPO on PendulumSwingup,
  PushT, StackCube, and G1 (K=8), plus StackCube REPPO with chunk size 4.
  Each check retained the configured architecture and losses, reduced the batch
  to four environments and two policy steps, used one minibatch/epoch, and
  exercised an optimizer update, finite losses, save/load, a resumed update,
  and SDE, ODE, and reverse-mean sampling.
- Fixed-state evaluation commands completed for a chunked StackCube checkpoint
  and a PushT checkpoint (four rollouts, eight physical steps).
- The two released REPPO demo assets matched their published SHA-256 checksums.
  Both loaded with their original observation layouts, produced finite actions
  with all three samplers, and stepped the GPU simulator.

A ManiSkill resume regression found during these checks was fixed: simulator
buffers created during inference-mode rollouts must also be restored under
inference mode. A real-simulator regression test covers this case.

These checks establish execution compatibility, not learning performance. They
do not rerun the paper's training campaigns, the full G1 depth sweep, every
MuJoCo task, or the complete demo videos. PushT PPO/WPO remain experimental.
MuJoCo Playground resumes reset episodes; ManiSkill can restore exposed runtime
state, but PhysX solver/contact caches are unavailable. See
[configuration provenance](configurations.md) for historical experiment settings
and the distinction between current code and the recorded paper runs.
