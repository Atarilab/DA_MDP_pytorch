# Release validation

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
