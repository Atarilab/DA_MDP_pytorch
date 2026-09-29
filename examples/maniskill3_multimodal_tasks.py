"""Symmetric ManiSkill tasks used for multimodality tests.

The tasks were reconstructed from Appendix D of Le et al., "Trust-Region
Diffusion Policies for Massively Parallel On-Policy RL" (2026). Two PushT
training resets are provided: ``PushTSymmetricTrain-v1`` is intentionally
diagnostic-aligned, whereas ``PushTTruDiTrain-v1`` implements the paper's
fully randomized block and goal poses. Rewards and success definitions retain
the published task design.
"""

from __future__ import annotations

import numpy as np
import torch
from typing import Any

import sapien
from mani_skill.envs.tasks.tabletop.push_t import PushTEnv, WhiteTableSceneBuilder
from mani_skill.envs.tasks.tabletop.stack_cube import StackCubeEnv
from mani_skill.envs.utils import randomization
from mani_skill.utils import common
from mani_skill.utils.building import actors
from mani_skill.utils.registration import register_env
from mani_skill.utils.scene_builder.table import TableSceneBuilder
from mani_skill.utils.structs.pose import Pose
from transforms3d.euler import euler2quat


def _z_quaternion(angles: torch.Tensor) -> torch.Tensor:
    quaternion = torch.zeros((angles.shape[0], 4), device=angles.device)
    quaternion[:, 0] = torch.cos(angles / 2)
    quaternion[:, 3] = torch.sin(angles / 2)
    return quaternion


def _z_heading_sin_cos(quaternions: torch.Tensor) -> torch.Tensor:
    """Return a continuous ``[cos(yaw), sin(yaw)]`` representation."""
    w, x, y, z = quaternions.unbind(dim=-1)
    cosine = 1 - 2 * (y.square() + z.square())
    sine = 2 * (w * z + x * y)
    return torch.stack((cosine, sine), dim=-1)


def _relative_heading_sin_cos(
    source_heading: torch.Tensor,
    target_heading: torch.Tensor,
) -> torch.Tensor:
    """Encode the signed yaw taking ``source`` to ``target``."""
    source_cosine, source_sine = source_heading.unbind(dim=-1)
    target_cosine, target_sine = target_heading.unbind(dim=-1)
    relative_cosine = source_cosine * target_cosine + source_sine * target_sine
    relative_sine = target_sine * source_cosine - target_cosine * source_sine
    return torch.stack((relative_cosine, relative_sine), dim=-1)


def _world_xy_to_heading_frame(
    vector: torch.Tensor,
    heading: torch.Tensor,
) -> torch.Tensor:
    """Rotate an XY vector from the world frame into ``heading``'s frame."""
    cosine, sine = heading.unbind(dim=-1)
    x, y = vector.unbind(dim=-1)
    return torch.stack((cosine * x + sine * y, -sine * x + cosine * y), dim=-1)


def _buffered_push_t_overlap(env: Any) -> torch.Tensor:
    """ManiSkill's same 64x64 raster arithmetic with reusable device buffers.

    Retains the full grid matmul, pixel quantization, clipping, and intersection
    definition. Cache only scene-constant masks/indices; poses remain dynamic.
    Returned overlaps own their storage and survive reuse of the raster buffer.
    """
    tee_to_world = env.quat_to_zrot(env.tee.pose.q)
    tee_to_world[:, :2, 2] = env.tee.pose.p[:, :2]
    transform = env.world_to_goal_trans @ tee_to_world
    batch_size = transform.shape[0]
    res = env.res
    cache_key = (id(env.tee_render), batch_size, res, str(transform.device))
    if getattr(env, "_overlap_cache_key", None) != cache_key:
        env._overlap_cache_key = cache_key
        # Retain the source so its Python id cannot be reused on reconfigure.
        env._overlap_source_render = env.tee_render
        mask = env.tee_render == 1
        env._overlap_pixels = mask.flatten().nonzero().squeeze(-1)
        env._overlap_goal_mask = env.tee_render.bool()
        env._overlap_goal_area = env._overlap_goal_mask.sum().float()
        env._overlap_raster = torch.zeros((batch_size, res, res), device=transform.device)
        env._overlap_batch_indices = torch.arange(batch_size, device=transform.device).view(-1, 1)
    transformed = (transform @ env.homo_uv.view(3, -1)).view(batch_size, 3, res, res)
    coordinates = transformed[:, :2] / transformed[:, -1].unsqueeze(1)
    tee_coordinates = coordinates.flatten(2).index_select(2, env._overlap_pixels)
    indices = (tee_coordinates * ((res / 2) / env.uv_half_width) + (res / 2)).long()
    invalid = ((indices < 0) | (indices >= res)).any(dim=1, keepdim=True)
    indices.masked_fill_(invalid, 0)
    raster = env._overlap_raster.zero_()
    raster[env._overlap_batch_indices, indices[:, 0], indices[:, 1]] = 1
    rendered = raster.permute(0, 2, 1).flip(1)
    intersection = (rendered.bool() & env._overlap_goal_mask).sum(dim=(-1, -2)).float()
    return intersection / env._overlap_goal_area


class _SymmetricPushTMixin:
    def __init__(self, *args: Any, optimize_overlap: bool = True, **kwargs: Any) -> None:
        if not isinstance(optimize_overlap, bool):
            raise ValueError("`optimize_overlap` must be a boolean.")
        self.optimize_overlap = optimize_overlap
        super().__init__(*args, **kwargs)

    workspace_low = (-0.3, -0.3)
    workspace_high = (0.1, 0.2)
    # Training and deterministic evaluation share this robot reset. Only the
    # training block yaw is randomized.
    robot_reset_qpos = (
        0.042819538,
        0.028472207,
        -0.198878360,
        -3.023456527,
        0.028077012,
        3.060920923,
        0.631430684,
    )
    # These names override ManiSkill's PushT class attributes.
    ee_starting_pos2D = torch.tensor(  # ruff: ignore[mixed-case-variable-in-class-scope]
        [-0.3207174, -0.05, 1.0e-3]
    )
    ee_starting_pos3D = torch.tensor(  # ruff: ignore[mixed-case-variable-in-class-scope]
        [-0.3207174, -0.05, 0.0154358]
    )

    def _reset_push_robot(self, env_idx: torch.Tensor) -> None:
        batch_size = len(env_idx)
        mean_qpos = np.asarray(self.robot_reset_qpos)
        if self._enhanced_determinism:
            noise = self._batched_episode_rng[env_idx].normal(
                0,
                self.robot_init_qpos_noise,
                len(mean_qpos),
            )
        else:
            noise = self._episode_rng.normal(
                0,
                self.robot_init_qpos_noise,
                (batch_size, len(mean_qpos)),
            )
        self.agent.reset(mean_qpos + noise)

    def _get_obs_extra(self, info: dict) -> dict[str, torch.Tensor]:
        """Expose a Markov, symmetry-aware PushT task representation.

        ManiSkill's standard PushT task has a fixed goal orientation, so its
        state observation contains only the goal position and omits object
        velocities. This task varies the object's orientation relative to the
        goal and benefits from explicit goal-relative features. Sine/cosine
        headings avoid the quaternion double-cover discontinuity while the
        inherited absolute poses preserve the original task state.
        """
        obs = super()._get_obs_extra(info)
        if self.obs_mode_struct.use_state:
            goal_heading = _z_heading_sin_cos(self.goal_tee.pose.q)
            object_heading = _z_heading_sin_cos(self.tee.pose.q)
            object_to_goal_xy = self.goal_tee.pose.p[:, :2] - self.tee.pose.p[:, :2]
            obs.update(
                goal_heading=goal_heading,
                object_heading=object_heading,
                object_to_goal_xy=object_to_goal_xy,
                object_to_goal_xy_goal_frame=_world_xy_to_heading_frame(
                    object_to_goal_xy,
                    goal_heading,
                ),
                object_to_goal_heading=_relative_heading_sin_cos(
                    object_heading,
                    goal_heading,
                ),
                tcp_to_object_pos=self.tee.pose.p - self.agent.tcp.pose.p,
                object_linear_velocity=self.tee.linear_velocity,
                object_angular_velocity=self.tee.angular_velocity,
            )
        return obs

    def _set_push_t_poses(
        self,
        env_idx: torch.Tensor,
        goal_xy: torch.Tensor,
        goal_angles: torch.Tensor,
        block_xy: torch.Tensor,
        block_angles: torch.Tensor,
    ) -> None:
        batch_size = len(env_idx)
        goal_xyz = torch.zeros((batch_size, 3), device=self.device)
        goal_xyz[:, :2] = goal_xy
        goal_xyz[:, 2] = 1.0e-3
        self.goal_tee.set_pose(Pose.create_from_pq(p=goal_xyz, q=_z_quaternion(goal_angles)))

        block_xyz = torch.zeros((batch_size, 3), device=self.device)
        block_xyz[:, :2] = block_xy
        block_xyz[:, 2] = 0.021
        self.tee.set_pose(Pose.create_from_pq(p=block_xyz, q=_z_quaternion(block_angles)))

        ee_goal_xyz = torch.zeros((batch_size, 3), device=self.device)
        ee_goal_xyz[:] = self.ee_starting_pos2D
        self.ee_goal_pos.set_pose(
            Pose.create_from_pq(p=ee_goal_xyz, q=euler2quat(0, np.pi / 2, 0))
        )

    def pseudo_render_intersection(self) -> torch.Tensor:
        # Recompute in batch so the observation/reward implementation remains
        # correct if a derived task later varies the goal pose.
        goal_to_world = self.quat_to_zrot(self.goal_tee.pose.q)
        goal_to_world[:, :2, 2] = self.goal_tee.pose.p[:, :2]
        if self.optimize_overlap:
            # Goal rotations are invertible. Retain the LU-based inverse used
            # by torch.linalg.inv, without its per-call CUDA error-status read.
            self.world_to_goal_trans = torch.linalg.inv_ex(goal_to_world, check_errors=False).inverse
            return _buffered_push_t_overlap(self)
        self.world_to_goal_trans = torch.linalg.inv(goal_to_world)
        return super().pseudo_render_intersection()

    def compute_dense_reward(
        self,
        obs: Any,
        action: torch.Tensor,
        info: dict,
    ) -> torch.Tensor:
        del obs, action
        block_angle = self.quat_to_z_euler(self.tee.pose.q)
        goal_angle = self.quat_to_z_euler(self.goal_tee.pose.q)
        rotation_reward = 0.5 * (((torch.cos(block_angle - goal_angle) + 1) / 2) ** 2)

        block_to_goal = torch.linalg.norm(
            self.tee.pose.p[:, :2] - self.goal_tee.pose.p[:, :2], dim=1
        )
        position_reward = 0.5 * ((1 - torch.tanh(5 * block_to_goal)) ** 2)

        tcp_to_block = torch.linalg.norm(self.agent.tcp.pose.p - self.tee.pose.p, dim=1)
        tcp_reward = torch.sqrt(1 - torch.tanh(5 * tcp_to_block)) / 20

        reward = rotation_reward + position_reward + tcp_reward
        reward[info["success"]] = 3.0
        return reward


@register_env("PushTSymmetricTrain-v1", max_episode_steps=100)
class PushTSymmetricTrainEnv(_SymmetricPushTMixin, PushTEnv):
    """PushT training task that randomizes only block yaw.

    The robot, goal, and block position match ``PushTSymmetricTest-v1`` so the
    deterministic diagnostic belongs to the training distribution.
    """

    def __init__(self, *args: Any, robot_init_qpos_noise: float = 0.0, **kwargs: Any) -> None:
        super().__init__(*args, robot_init_qpos_noise=robot_init_qpos_noise, **kwargs)

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict) -> None:
        del options
        with torch.device(self.device):
            batch_size = len(env_idx)
            self.table_scene.initialize(env_idx)
            self._reset_push_robot(env_idx)
            workspace_center = (
                torch.tensor(self.workspace_low) + torch.tensor(self.workspace_high)
            ) / 2
            xy = workspace_center.expand(batch_size, -1).clone()
            block_angles = torch.rand(batch_size) * (2 * torch.pi)
            self._set_push_t_poses(
                env_idx,
                xy,
                torch.zeros(batch_size),
                xy,
                block_angles,
            )


@register_env("PushTTruDiTrain-v1", max_episode_steps=100)
class PushTTruDiTrainEnv(_SymmetricPushTMixin, PushTEnv):
    """Fully randomized PushT training environment from TruDi Appendix D.1.

    The block and goal positions are sampled independently over the published
    workspace and both Z-axis rotations are uniform over one complete turn.
    The deterministic robot reset is shared with the symmetric test task so
    this variant changes only the four pose quantities specified by TruDi.
    """

    def __init__(self, *args: Any, robot_init_qpos_noise: float = 0.0, **kwargs: Any) -> None:
        super().__init__(*args, robot_init_qpos_noise=robot_init_qpos_noise, **kwargs)

    def _sample_workspace_xy(self, batch_size: int) -> torch.Tensor:
        low = torch.tensor(self.workspace_low, device=self.device)
        high = torch.tensor(self.workspace_high, device=self.device)
        return low + torch.rand((batch_size, 2), device=self.device) * (high - low)

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict) -> None:
        del options
        with torch.device(self.device):
            batch_size = len(env_idx)
            self.table_scene.initialize(env_idx)
            self._reset_push_robot(env_idx)
            self._set_push_t_poses(
                env_idx,
                self._sample_workspace_xy(batch_size),
                torch.rand(batch_size, device=self.device) * (2 * torch.pi),
                self._sample_workspace_xy(batch_size),
                torch.rand(batch_size, device=self.device) * (2 * torch.pi),
            )


@register_env("PushTSymmetricTest-v1", max_episode_steps=100)
class PushTSymmetricTestEnv(_SymmetricPushTMixin, PushTEnv):
    """Deterministic 180-degree PushT multimodality evaluation task."""

    def __init__(
        self,
        *args: Any,
        robot_init_qpos_noise: float = 0.0,
        test_block_yaw: float = np.pi,
        **kwargs: Any,
    ) -> None:
        self.test_block_yaw = float(test_block_yaw)
        if not np.isfinite(self.test_block_yaw):
            raise ValueError("`test_block_yaw` must be finite.")
        super().__init__(*args, robot_init_qpos_noise=robot_init_qpos_noise, **kwargs)

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict) -> None:
        del options
        with torch.device(self.device):
            batch_size = len(env_idx)
            self.table_scene.initialize(env_idx)
            self._reset_push_robot(env_idx)
            workspace_center = (
                torch.tensor(self.workspace_low) + torch.tensor(self.workspace_high)
            ) / 2
            xy = workspace_center.expand(batch_size, -1).clone()
            self._set_push_t_poses(
                env_idx,
                xy,
                torch.zeros(batch_size),
                xy,
                torch.full((batch_size,), self.test_block_yaw),
            )


class _SymmetricStackCubeMixin:
    # Sample both cubes independently over a workspace that contains the
    # deterministic TruDi diagnostic poses in its interior.  Sharing the
    # standard StackCube random center capped pair separation at 0.4 m, while
    # the diagnostic cubes are 0.7 m apart.
    cube_spawn_low = (-0.2, -0.4)
    cube_spawn_high = (0.2, 0.4)
    test_cube_a_xy = (0.0, -0.35)
    test_cube_b_xy = (0.0, 0.35)

    def __init__(
        self,
        *args: Any,
        sample_stacking_order: bool = False,
        stack_observation_mode: str = "balanced",
        legacy_checkpoint_evaluation: bool = False,
        **kwargs: Any,
    ) -> None:
        """Optionally sample an observable A-on-B/B-on-A goal per episode.

        The default preserves the genuinely multimodal task in which both
        stack orders are valid.  The opt-in variant follows the literal
        StackCube-Train description in TruDi Appendix D.2: a target order is
        sampled independently for every reset environment.  The paper still
        specifies symmetric ``min``/``max`` dense shaping, so the sampled goal
        selects terminal success while leaving that shaping unchanged.
        """
        self.sample_stacking_order = bool(sample_stacking_order)
        if stack_observation_mode not in ("legacy", "balanced"):
            raise ValueError("stack_observation_mode must be 'legacy' or 'balanced'.")
        if stack_observation_mode != "balanced" and not legacy_checkpoint_evaluation:
            raise ValueError(
                "StackCube training requires stack_observation_mode='balanced'. "
                "Legacy observations are available only for old-checkpoint evaluation."
            )
        self.legacy_checkpoint_evaluation = bool(legacy_checkpoint_evaluation)
        # Preserve the input layout of existing checkpoints. New balanced
        # experiments omit the discontinuous nearest-object selector: at an
        # equidistant state it arbitrarily points toward cube A. Both object
        # poses, TCP offsets, dynamics and possible stacking goals remain.
        self.stack_observation_mode = stack_observation_mode
        self._stack_goal_a_on_b: torch.Tensor | None = None
        super().__init__(*args, **kwargs)

    def _sample_stacking_goals(self, env_idx: torch.Tensor) -> None:
        if not self.sample_stacking_order:
            return
        if self._stack_goal_a_on_b is None:
            self._stack_goal_a_on_b = torch.zeros(
                self.num_envs,
                dtype=torch.bool,
                device=self.device,
            )
        self._stack_goal_a_on_b[env_idx] = torch.rand(
            len(env_idx),
            device=self.device,
        ) < 0.5

    def _sample_cube_xy(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample both cubes over the full workspace while rejecting overlap."""
        sampler = randomization.UniformPlacementSampler(
            bounds=[self.cube_spawn_low, self.cube_spawn_high],
            batch_size=batch_size,
            device=self.device,
        )
        radius = torch.linalg.norm(torch.tensor([0.02, 0.02])) + 0.001
        cube_a_xy = sampler.sample(radius, 100)
        cube_b_xy = sampler.sample(radius, 100, verbose=False)
        return cube_a_xy, cube_b_xy

    def _stack_goal_mask(self) -> torch.Tensor:
        if self._stack_goal_a_on_b is None:
            raise RuntimeError("Stacking goals must be sampled before observations or evaluation.")
        return self._stack_goal_a_on_b

    def _select_stack_order(
        self,
        a_on_b: torch.Tensor,
        b_on_a: torch.Tensor,
    ) -> torch.Tensor:
        if self.sample_stacking_order:
            return torch.where(self._stack_goal_mask(), a_on_b, b_on_a)
        if a_on_b.dtype == torch.bool:
            return a_on_b | b_on_a
        return torch.maximum(a_on_b, b_on_a)

    def _load_scene(self, options: dict) -> None:
        del options
        self.cube_half_size = common.to_tensor([0.02] * 3, device=self.device)
        # TruDi's StackCube figures use the same white tabletop presentation
        # as PushT.  WhiteTableSceneBuilder changes render materials only for
        # the Panda used here; collision geometry and the standard keyframe
        # remain unchanged.
        table_builder = (
            TableSceneBuilder
            if self.backend.render_backend == "none"
            else WhiteTableSceneBuilder
        )
        self.table_scene = table_builder(
            env=self,
            robot_init_qpos_noise=self.robot_init_qpos_noise,
        )
        self.table_scene.build()
        self.cubeA = actors.build_cube(
            self.scene,
            half_size=0.02,
            color=[1, 0, 0, 1],
            name="cubeA",
            initial_pose=sapien.Pose(p=[0, 0, 0.1]),
        )
        self.cubeB = actors.build_cube(
            self.scene,
            half_size=0.02,
            color=[0, 0, 1, 1],
            name="cubeB",
            initial_pose=sapien.Pose(p=[1, 0, 0.1]),
        )

    def _is_on_top(self, top: torch.Tensor, bottom: torch.Tensor) -> torch.Tensor:
        offset = top - bottom
        xy_aligned = (
            torch.linalg.norm(offset[:, :2], dim=1)
            <= torch.linalg.norm(self.cube_half_size[:2]) + 0.005
        )
        z_aligned = torch.abs(offset[:, 2] - 2 * self.cube_half_size[2]) <= 0.005
        return xy_aligned & z_aligned

    def _get_obs_extra(self, info: dict) -> dict[str, torch.Tensor]:
        """Add dynamics and balanced features for both valid stack orders."""
        obs = super()._get_obs_extra(info)
        if self.obs_mode_struct.use_state:
            tcp = self.agent.tcp.pose.p
            cube_a = self.cubeA.pose.p
            cube_b = self.cubeB.pose.p
            tcp_to_a = cube_a - tcp
            tcp_to_b = cube_b - tcp
            a_is_nearest = torch.linalg.norm(tcp_to_a, dim=1) <= torch.linalg.norm(
                tcp_to_b,
                dim=1,
            )
            goal_a_on_b = torch.cat(
                (cube_b[:, :2], (cube_b[:, 2] + 2 * self.cube_half_size[2])[:, None]),
                dim=1,
            )
            goal_b_on_a = torch.cat(
                (cube_a[:, :2], (cube_a[:, 2] + 2 * self.cube_half_size[2])[:, None]),
                dim=1,
            )
            cube_a_heading = _z_heading_sin_cos(self.cubeA.pose.q)
            cube_b_heading = _z_heading_sin_cos(self.cubeB.pose.q)
            cube_a_grasped = info.get("is_cubeA_grasped")
            cube_b_grasped = info.get("is_cubeB_grasped")
            if cube_a_grasped is None:
                cube_a_grasped = self.agent.is_grasping(self.cubeA)
            if cube_b_grasped is None:
                cube_b_grasped = self.agent.is_grasping(self.cubeB)
            obs.update(
                cubeA_heading=cube_a_heading,
                cubeB_heading=cube_b_heading,
                cubeA_to_cubeB_heading=_relative_heading_sin_cos(
                    cube_a_heading,
                    cube_b_heading,
                ),
                cubeB_to_cubeA_heading=_relative_heading_sin_cos(
                    cube_b_heading,
                    cube_a_heading,
                ),
                cubeB_to_cubeA_pos=cube_a - cube_b,
                cubeA_to_stack_on_cubeB_pos=goal_a_on_b - cube_a,
                cubeB_to_stack_on_cubeA_pos=goal_b_on_a - cube_b,
                cube_pair_center=(cube_a + cube_b) / 2,
                cube_pair_abs_delta=torch.abs(cube_b - cube_a),
                tcp_to_nearest_cube_pos=torch.where(
                    a_is_nearest[:, None],
                    tcp_to_a,
                    tcp_to_b,
                ),
                cubeA_linear_velocity=self.cubeA.linear_velocity,
                cubeA_angular_velocity=self.cubeA.angular_velocity,
                cubeB_linear_velocity=self.cubeB.linear_velocity,
                cubeB_angular_velocity=self.cubeB.angular_velocity,
                cubeA_grasped=torch.as_tensor(
                    cube_a_grasped,
                    device=self.device,
                    dtype=cube_a.dtype,
                ).reshape(-1, 1),
                cubeB_grasped=torch.as_tensor(
                    cube_b_grasped,
                    device=self.device,
                    dtype=cube_b.dtype,
                ).reshape(-1, 1),
            )
            if self.stack_observation_mode == "balanced":
                del obs["tcp_to_nearest_cube_pos"]
            if self.sample_stacking_order:
                goal_a_on_b = self._stack_goal_mask()
                obs["stacking_order_goal"] = torch.stack(
                    (goal_a_on_b, ~goal_a_on_b),
                    dim=-1,
                ).to(dtype=cube_a.dtype)
        return obs

    def evaluate(self) -> dict[str, torch.Tensor]:
        cube_a_on_b = self._is_on_top(self.cubeA.pose.p, self.cubeB.pose.p)
        cube_b_on_a = self._is_on_top(self.cubeB.pose.p, self.cubeA.pose.p)
        cube_a_static = self.cubeA.is_static(lin_thresh=1.0e-2, ang_thresh=0.5)
        cube_b_static = self.cubeB.is_static(lin_thresh=1.0e-2, ang_thresh=0.5)
        cube_a_grasped = self.agent.is_grasping(self.cubeA)
        cube_b_grasped = self.agent.is_grasping(self.cubeB)
        success_a_on_b = cube_a_on_b & cube_a_static & ~cube_a_grasped
        success_b_on_a = cube_b_on_a & cube_b_static & ~cube_b_grasped
        success = self._select_stack_order(success_a_on_b, success_b_on_a)
        result = {
            "is_cubeA_grasped": cube_a_grasped,
            "is_cubeB_grasped": cube_b_grasped,
            "is_cubeA_on_cubeB": cube_a_on_b,
            "is_cubeB_on_cubeA": cube_b_on_a,
            "is_cubeA_static": cube_a_static,
            "is_cubeB_static": cube_b_static,
            "success_A_on_B": success_a_on_b,
            "success_B_on_A": success_b_on_a,
            "success": success,
        }
        if self.sample_stacking_order:
            goal_a_on_b = self._stack_goal_mask()
            result.update(
                goal_A_on_B=goal_a_on_b,
                goal_B_on_A=~goal_a_on_b,
                selected_stack_complete=torch.where(
                    goal_a_on_b,
                    cube_a_on_b,
                    cube_b_on_a,
                ),
            )
        return result

    def compute_dense_reward(
        self,
        obs: Any,
        action: torch.Tensor,
        info: dict,
    ) -> torch.Tensor:
        del obs, action
        tcp = self.agent.tcp.pose.p
        cube_a = self.cubeA.pose.p
        cube_b = self.cubeB.pose.p

        nearest_distance = torch.minimum(
            torch.linalg.norm(tcp - cube_a, dim=1),
            torch.linalg.norm(tcp - cube_b, dim=1),
        )
        reward = 2 * (1 - torch.tanh(5 * nearest_distance))

        goal_a_on_b = torch.cat(
            (cube_b[:, :2], (cube_b[:, 2] + 2 * self.cube_half_size[2])[:, None]),
            dim=1,
        )
        goal_b_on_a = torch.cat(
            (cube_a[:, :2], (cube_a[:, 2] + 2 * self.cube_half_size[2])[:, None]),
            dim=1,
        )
        place_a_on_b = 1 - torch.tanh(5 * torch.linalg.norm(goal_a_on_b - cube_a, dim=1))
        place_b_on_a = 1 - torch.tanh(5 * torch.linalg.norm(goal_b_on_a - cube_b, dim=1))
        # Appendix D.2 explicitly retains symmetric maximum shaping even when
        # the training goal order is sampled per episode.
        place_reward = torch.maximum(place_a_on_b, place_b_on_a)

        either_grasped = info["is_cubeA_grasped"] | info["is_cubeB_grasped"]
        reward[either_grasped] = (4 + place_reward)[either_grasped]

        a_on_b = info["is_cubeA_on_cubeB"]
        b_on_a = info["is_cubeB_on_cubeA"]
        stacked = a_on_b | b_on_a
        top_grasped = torch.where(a_on_b, info["is_cubeA_grasped"], info["is_cubeB_grasped"])
        gripper_width = (self.agent.robot.get_qlimits()[0, -1, 1] * 2).to(self.device)
        ungrasp_reward = torch.sum(self.agent.robot.get_qpos()[:, -2:], dim=1) / gripper_width
        ungrasp_reward[~top_grasped] = 1.0

        top_linear_speed = torch.where(
            a_on_b,
            torch.linalg.norm(self.cubeA.linear_velocity, dim=1),
            torch.linalg.norm(self.cubeB.linear_velocity, dim=1),
        )
        top_angular_speed = torch.where(
            a_on_b,
            torch.linalg.norm(self.cubeA.angular_velocity, dim=1),
            torch.linalg.norm(self.cubeB.angular_velocity, dim=1),
        )
        static_reward = 1 - torch.tanh(10 * top_linear_speed + top_angular_speed)
        reward[stacked] = (6 + (ungrasp_reward + static_reward) / 2)[stacked]
        reward[info["success"]] = 8.0
        return reward


@register_env("StackCubeSymmetricTrain-v1", max_episode_steps=50)
class StackCubeSymmetricTrainEnv(_SymmetricStackCubeMixin, StackCubeEnv):
    """Randomized, order-symmetric StackCube task from Appendix D.2."""

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict) -> None:
        del options
        with torch.device(self.device):
            batch_size = len(env_idx)
            self.table_scene.initialize(env_idx)
            self._sample_stacking_goals(env_idx)
            cube_a_xy, cube_b_xy = self._sample_cube_xy(batch_size)
            xyz = torch.zeros((batch_size, 3))
            xyz[:, 2] = 0.02
            xyz[:, :2] = cube_a_xy
            cube_a_q = randomization.random_quaternions(
                batch_size,
                lock_x=True,
                lock_y=True,
                lock_z=False,
            )
            self.cubeA.set_pose(Pose.create_from_pq(p=xyz.clone(), q=cube_a_q))
            xyz[:, :2] = cube_b_xy
            cube_b_q = randomization.random_quaternions(
                batch_size,
                lock_x=True,
                lock_y=True,
                lock_z=False,
            )
            self.cubeB.set_pose(Pose.create_from_pq(p=xyz, q=cube_b_q))


@register_env("StackCubeSymmetricTest-v1", max_episode_steps=50)
class StackCubeSymmetricTestEnv(_SymmetricStackCubeMixin, StackCubeEnv):
    """Deterministic wide-separation StackCube multimodality evaluation task."""

    def __init__(
        self,
        *args: Any,
        robot_init_qpos_noise: float = 0.0,
        sample_stacking_order: bool = False,
        **kwargs: Any,
    ) -> None:
        # TruDi's deterministic test task accepts both modes.  Ignore the
        # training-only option when a resolved training config is reused for
        # rendering or evaluation.
        del sample_stacking_order
        super().__init__(
            *args,
            robot_init_qpos_noise=robot_init_qpos_noise,
            sample_stacking_order=False,
            **kwargs,
        )

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict) -> None:
        del options
        with torch.device(self.device):
            batch_size = len(env_idx)
            self.table_scene.initialize(env_idx)
            cube_a_xyz = torch.zeros((batch_size, 3))
            cube_a_xyz[:, :2] = torch.tensor(self.test_cube_a_xy)
            cube_a_xyz[:, 2] = 0.02
            cube_b_xyz = cube_a_xyz.clone()
            cube_b_xyz[:, :2] = torch.tensor(self.test_cube_b_xy)
            identity = torch.zeros((batch_size, 4))
            identity[:, 0] = 1
            self.cubeA.set_pose(Pose.create_from_pq(p=cube_a_xyz, q=identity))
            self.cubeB.set_pose(Pose.create_from_pq(p=cube_b_xyz, q=identity))


__all__ = [
    "PushTSymmetricTestEnv",
    "PushTSymmetricTrainEnv",
    "PushTTruDiTrainEnv",
    "StackCubeSymmetricTestEnv",
    "StackCubeSymmetricTrainEnv",
]
