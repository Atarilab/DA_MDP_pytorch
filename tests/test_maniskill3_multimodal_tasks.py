from __future__ import annotations

# Optional simulator imports must follow the dependency checks.
# ruff: file-ignore[module-import-not-at-top-of-file]

import pathlib
import torch
from types import SimpleNamespace

import pytest
import yaml

gym = pytest.importorskip("gymnasium")
pytest.importorskip("mani_skill")
from mani_skill.envs.tasks.tabletop.push_t import WhiteTableSceneBuilder
from mani_skill.utils.scene_builder.table import TableSceneBuilder

from examples.maniskill3_multimodal_tasks import (
    PushTSymmetricTestEnv,
    PushTSymmetricTrainEnv,
    PushTTruDiTrainEnv,
    StackCubeSymmetricTestEnv,
    _SymmetricPushTMixin,
    _SymmetricStackCubeMixin,
    _z_heading_sin_cos,
)


class _FixedGoalPushTBase:
    def _get_obs_extra(self, info: dict) -> dict[str, torch.Tensor]:
        del info
        return {
            "goal_pos": self.goal_tee.pose.p,
            "obj_pose": self.tee.pose.raw_pose,
        }


class _ObservableSymmetricPushT(_SymmetricPushTMixin, _FixedGoalPushTBase):
    pass


def _pose(position: list[float], quaternion: list[float]) -> SimpleNamespace:
    p = torch.tensor([position], dtype=torch.float32)
    q = torch.tensor([quaternion], dtype=torch.float32)
    return SimpleNamespace(p=p, q=q, raw_pose=torch.cat((p, q), dim=-1))


def _actor(position: list[float], quaternion: list[float]) -> SimpleNamespace:
    return SimpleNamespace(
        pose=_pose(position, quaternion),
        linear_velocity=torch.tensor([[0.1, -0.2, 0.3]]),
        angular_velocity=torch.tensor([[-0.4, 0.5, -0.6]]),
    )


def _make_push_env(*, use_state: bool = True) -> _ObservableSymmetricPushT:
    env = _ObservableSymmetricPushT()
    env.obs_mode_struct = SimpleNamespace(use_state=use_state)
    env.goal_tee = SimpleNamespace(pose=_pose([0.1, -0.2, 0.001], [1.0, 0.0, 0.0, 0.0]))
    env.tee = _actor([0.0, 0.0, 0.02], [1.0, 0.0, 0.0, 0.0])
    env.agent = SimpleNamespace(tcp=SimpleNamespace(pose=_pose([-0.1, 0.2, 0.1], [1.0, 0.0, 0.0, 0.0])))
    return env


def test_z_heading_features_are_quaternion_sign_invariant() -> None:
    quaternion = torch.tensor([[0.5, 0.0, 0.0, 0.8660254]])

    torch.testing.assert_close(
        _z_heading_sin_cos(quaternion),
        _z_heading_sin_cos(-quaternion),
    )


def test_symmetric_pusht_state_observes_goal_orientation_and_dynamics() -> None:
    env = _make_push_env()

    first = env._get_obs_extra({})
    env.goal_tee.pose.q = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
    second = env._get_obs_extra({})

    expected_features = {
        "goal_heading",
        "object_heading",
        "object_to_goal_xy",
        "object_to_goal_xy_goal_frame",
        "object_to_goal_heading",
        "tcp_to_object_pos",
        "object_linear_velocity",
        "object_angular_velocity",
    }
    assert expected_features <= set(first)
    assert torch.equal(first["goal_pos"], second["goal_pos"])
    assert torch.equal(first["obj_pose"], second["obj_pose"])
    assert not torch.equal(first["goal_heading"], second["goal_heading"])
    assert not torch.equal(
        first["object_to_goal_heading"],
        second["object_to_goal_heading"],
    )
    torch.testing.assert_close(first["object_linear_velocity"], env.tee.linear_velocity)
    torch.testing.assert_close(first["object_angular_velocity"], env.tee.angular_velocity)


def test_symmetric_pusht_goal_frame_features_are_geometrically_correct() -> None:
    env = _make_push_env()
    half_sqrt_two = 2**-0.5
    env.goal_tee.pose = _pose([1.0, 2.0, 0.001], [half_sqrt_two, 0.0, 0.0, half_sqrt_two])
    env.tee.pose = _pose([0.0, 2.0, 0.02], [1.0, 0.0, 0.0, 0.0])

    obs = env._get_obs_extra({})

    torch.testing.assert_close(obs["object_to_goal_xy"], torch.tensor([[1.0, 0.0]]))
    torch.testing.assert_close(
        obs["object_to_goal_xy_goal_frame"],
        torch.tensor([[0.0, -1.0]]),
        atol=1.0e-6,
        rtol=1.0e-6,
    )
    torch.testing.assert_close(
        obs["object_to_goal_heading"],
        torch.tensor([[0.0, 1.0]]),
        atol=1.0e-6,
        rtol=1.0e-6,
    )


def test_symmetric_pusht_non_state_observation_is_unchanged() -> None:
    env = _make_push_env(use_state=False)

    assert set(env._get_obs_extra({})) == {"goal_pos", "obj_pose"}


class _StandardStackCubeBase:
    def _get_obs_extra(self, info: dict) -> dict[str, torch.Tensor]:
        del info
        return {
            "tcp_pose": self.agent.tcp.pose.raw_pose,
            "cubeA_pose": self.cubeA.pose.raw_pose,
            "cubeB_pose": self.cubeB.pose.raw_pose,
            "tcp_to_cubeA_pos": self.cubeA.pose.p - self.agent.tcp.pose.p,
            "tcp_to_cubeB_pos": self.cubeB.pose.p - self.agent.tcp.pose.p,
            "cubeA_to_cubeB_pos": self.cubeB.pose.p - self.cubeA.pose.p,
        }


class _ObservableSymmetricStackCube(_SymmetricStackCubeMixin, _StandardStackCubeBase):
    pass


def _make_stack_env(*, use_state: bool = True) -> _ObservableSymmetricStackCube:
    env = _ObservableSymmetricStackCube()
    env.device = torch.device("cpu")
    env.obs_mode_struct = SimpleNamespace(use_state=use_state)
    env.cube_half_size = torch.tensor([0.02, 0.02, 0.02])
    env.cubeA = _actor([0.0, 0.0, 0.02], [1.0, 0.0, 0.0, 0.0])
    env.cubeB = _actor([0.1, 0.2, 0.02], [0.0, 0.0, 0.0, 1.0])
    env.cubeB.linear_velocity = torch.tensor([[0.7, -0.8, 0.9]])
    env.cubeB.angular_velocity = torch.tensor([[-1.0, 1.1, -1.2]])
    env.agent = SimpleNamespace(
        tcp=SimpleNamespace(pose=_pose([-0.1, 0.0, 0.1], [1.0, 0.0, 0.0, 0.0])),
        is_grasping=lambda actor: torch.tensor([actor is env.cubeA]),
    )
    return env


def test_symmetric_stackcube_observes_both_modes_and_object_dynamics() -> None:
    env = _make_stack_env()
    assert env.stack_observation_mode == "balanced"

    obs = env._get_obs_extra(
        {
            "is_cubeA_grasped": torch.tensor([True]),
            "is_cubeB_grasped": torch.tensor([False]),
        }
    )

    torch.testing.assert_close(
        obs["cubeA_to_stack_on_cubeB_pos"],
        torch.tensor([[0.1, 0.2, 0.04]]),
    )
    torch.testing.assert_close(
        obs["cubeB_to_stack_on_cubeA_pos"],
        torch.tensor([[-0.1, -0.2, 0.04]]),
    )
    torch.testing.assert_close(obs["cubeB_to_cubeA_pos"], torch.tensor([[-0.1, -0.2, 0.0]]))
    torch.testing.assert_close(obs["cube_pair_abs_delta"], torch.tensor([[0.1, 0.2, 0.0]]))
    torch.testing.assert_close(obs["cubeA_linear_velocity"], env.cubeA.linear_velocity)
    torch.testing.assert_close(obs["cubeB_angular_velocity"], env.cubeB.angular_velocity)
    torch.testing.assert_close(obs["cubeA_grasped"], torch.tensor([[1.0]]))
    torch.testing.assert_close(obs["cubeB_grasped"], torch.tensor([[0.0]]))
    assert "tcp_to_nearest_cube_pos" not in obs
    assert {"tcp_to_cubeA_pos", "tcp_to_cubeB_pos"} <= obs.keys()


def test_legacy_stack_constructor_requires_checkpoint_evaluation():
    with pytest.raises(ValueError, match="old-checkpoint evaluation"):
        _ObservableSymmetricStackCube(stack_observation_mode="legacy")
    env = _ObservableSymmetricStackCube(
        stack_observation_mode="legacy", legacy_checkpoint_evaluation=True
    )
    assert env.stack_observation_mode == "legacy"


def test_symmetric_stackcube_features_transform_consistently_when_cubes_swap() -> None:
    env = _make_stack_env()
    info = {
        "is_cubeA_grasped": torch.tensor([False]),
        "is_cubeB_grasped": torch.tensor([False]),
    }
    original = env._get_obs_extra(info)

    env.cubeA, env.cubeB = env.cubeB, env.cubeA
    swapped = env._get_obs_extra(info)

    torch.testing.assert_close(original["cube_pair_center"], swapped["cube_pair_center"])
    torch.testing.assert_close(original["cube_pair_abs_delta"], swapped["cube_pair_abs_delta"])
    torch.testing.assert_close(
        original["cubeA_to_stack_on_cubeB_pos"],
        swapped["cubeB_to_stack_on_cubeA_pos"],
    )
    torch.testing.assert_close(
        original["cubeA_linear_velocity"],
        swapped["cubeB_linear_velocity"],
    )


def test_symmetric_stackcube_non_state_observation_is_unchanged() -> None:
    env = _make_stack_env(use_state=False)

    assert set(env._get_obs_extra({})) == {
        "tcp_pose",
        "cubeA_pose",
        "cubeB_pose",
        "tcp_to_cubeA_pos",
        "tcp_to_cubeB_pos",
        "cubeA_to_cubeB_pos",
    }


def test_balanced_stack_observation_is_exchange_equivariant_even_at_exact_tie() -> None:
    env = _make_stack_env()
    env.stack_observation_mode = "balanced"
    env.agent.tcp.pose = _pose([0.0, 0.0, 0.1], [1.0, 0.0, 0.0, 0.0])
    env.cubeA.pose = _pose([0.0, -0.35, 0.02], [1.0, 0.0, 0.0, 0.0])
    env.cubeB.pose = _pose([0.0, 0.35, 0.02], [1.0, 0.0, 0.0, 0.0])
    info = {"is_cubeA_grasped": torch.tensor([False]), "is_cubeB_grasped": torch.tensor([False])}
    original = env._get_obs_extra(info)
    assert "tcp_to_nearest_cube_pos" not in original
    assert "stacking_order_goal" not in original
    env.cubeA, env.cubeB = env.cubeB, env.cubeA
    swapped = env._get_obs_extra(info)
    for key, value in original.items():
        exchanged_key = key.replace("cubeA", "CUBE_TMP").replace("cubeB", "cubeA").replace("CUBE_TMP", "cubeB")
        torch.testing.assert_close(value, swapped[exchanged_key], msg=key)


def test_balanced_stack_observation_has_no_jump_across_nearest_cube_boundary() -> None:
    env = _make_stack_env()
    env.stack_observation_mode = "balanced"
    env.cubeA.pose = _pose([0.0, -0.35, 0.02], [1.0, 0.0, 0.0, 0.0])
    env.cubeB.pose = _pose([0.0, 0.35, 0.02], [1.0, 0.0, 0.0, 0.0])
    info = {"is_cubeA_grasped": torch.tensor([False]), "is_cubeB_grasped": torch.tensor([False])}
    env.agent.tcp.pose = _pose([0.0, -1.e-7, 0.1], [1.0, 0.0, 0.0, 0.0])
    left = env._get_obs_extra(info)
    env.agent.tcp.pose = _pose([0.0, 1.e-7, 0.1], [1.0, 0.0, 0.0, 0.0])
    right = env._get_obs_extra(info)
    for key, value in left.items():
        torch.testing.assert_close(value, right[key], atol=3.e-7, rtol=0, msg=key)


def test_sampled_stackcube_goal_is_observable_and_selects_success_order() -> None:
    env = _make_stack_env()
    env.sample_stacking_order = True
    env._stack_goal_a_on_b = torch.tensor([True])

    obs = env._get_obs_extra(
        {
            "is_cubeA_grasped": torch.tensor([False]),
            "is_cubeB_grasped": torch.tensor([False]),
        }
    )

    torch.testing.assert_close(obs["stacking_order_goal"], torch.tensor([[1.0, 0.0]]))
    assert env._select_stack_order(torch.tensor([True]), torch.tensor([False])).item()
    env._stack_goal_a_on_b[:] = False
    obs = env._get_obs_extra(
        {
            "is_cubeA_grasped": torch.tensor([False]),
            "is_cubeB_grasped": torch.tensor([False]),
        }
    )
    torch.testing.assert_close(obs["stacking_order_goal"], torch.tensor([[0.0, 1.0]]))
    assert not env._select_stack_order(torch.tensor([True]), torch.tensor([False])).item()


def test_sampled_stackcube_goals_update_only_reset_environments() -> None:
    env = _make_stack_env()
    env.sample_stacking_order = True
    env.num_envs = 4
    env._stack_goal_a_on_b = torch.tensor([True, True, False, False])

    torch.manual_seed(7)
    env._sample_stacking_goals(torch.tensor([1, 3]))

    assert env._stack_goal_a_on_b[0].item()
    assert not env._stack_goal_a_on_b[2].item()


def test_stackcube_training_spawn_contains_test_pose_and_rejects_overlap() -> None:
    env = _make_stack_env()
    batch_size = 4096
    cube_a_xy, cube_b_xy = env._sample_cube_xy(batch_size)
    low = torch.tensor(env.cube_spawn_low)
    high = torch.tensor(env.cube_spawn_high)
    test_cube_xy = torch.tensor([env.test_cube_a_xy, env.test_cube_b_xy])

    assert torch.all(test_cube_xy > low)
    assert torch.all(test_cube_xy < high)
    assert torch.all(cube_a_xy >= low)
    assert torch.all(cube_a_xy <= high)
    assert torch.all(cube_b_xy >= low)
    assert torch.all(cube_b_xy <= high)
    minimum_center_distance = 2 * torch.linalg.norm(torch.tensor([0.02, 0.02])) + 0.002
    assert torch.all(
        torch.linalg.norm(cube_a_xy - cube_b_xy, dim=1) > minimum_center_distance
    )


def test_symmetric_pusht_train_and_test_share_robot_reset_mean() -> None:
    environments = [
        gym.make(
            task_id,
            num_envs=1,
            obs_mode="state",
            control_mode="pd_joint_delta_pos",
            render_mode="rgb_array",
            sim_backend="physx_cpu",
            robot_init_qpos_noise=0.0,
        )
        for task_id in ("PushTSymmetricTrain-v1", "PushTSymmetricTest-v1")
    ]
    try:
        for env in environments:
            env.reset(seed=10_000)
        train_env: PushTSymmetricTrainEnv = environments[0].unwrapped
        test_env: PushTSymmetricTestEnv = environments[1].unwrapped
        expected_qpos = torch.tensor(train_env.robot_reset_qpos)

        torch.testing.assert_close(train_env.agent.robot.get_qpos()[0], expected_qpos)
        torch.testing.assert_close(test_env.agent.robot.get_qpos()[0], expected_qpos)
        torch.testing.assert_close(
            train_env.agent.tcp.pose.p[0],
            test_env.agent.tcp.pose.p[0],
        )
    finally:
        for env in environments:
            env.close()


def test_symmetric_pusht_training_randomizes_only_block_yaw() -> None:
    env = gym.make(
        "PushTSymmetricTrain-v1",
        num_envs=1,
        obs_mode="state",
        control_mode="pd_joint_delta_pos",
        render_mode="rgb_array",
        sim_backend="physx_cpu",
    )
    try:
        base_env: PushTSymmetricTrainEnv = env.unwrapped
        expected_xy = torch.tensor([[-0.1, -0.05]])
        expected_qpos = torch.tensor([base_env.robot_reset_qpos])
        block_yaws = []
        reference_tcp = None

        for seed in range(1234, 1250):
            env.reset(seed=seed)
            block_yaws.append(base_env.quat_to_z_euler(base_env.tee.pose.q)[0].clone())
            if reference_tcp is None:
                reference_tcp = base_env.agent.tcp.pose.p.clone()

            torch.testing.assert_close(base_env.tee.pose.p[:, :2], expected_xy)
            torch.testing.assert_close(base_env.goal_tee.pose.p[:, :2], expected_xy)
            torch.testing.assert_close(base_env.agent.robot.get_qpos(), expected_qpos)
            torch.testing.assert_close(base_env.agent.tcp.pose.p, reference_tcp)
            torch.testing.assert_close(
                base_env.quat_to_z_euler(base_env.goal_tee.pose.q),
                torch.zeros(1),
            )

        sampled_yaws = torch.stack(block_yaws)
        assert torch.var(sampled_yaws) > 1.0
    finally:
        env.close()


def test_trudi_pusht_training_randomizes_both_positions_and_yaws() -> None:
    env = gym.make(
        "PushTTruDiTrain-v1",
        num_envs=1,
        obs_mode="state",
        control_mode="pd_joint_delta_pos",
        render_mode="rgb_array",
        sim_backend="physx_cpu",
    )
    try:
        base_env: PushTTruDiTrainEnv = env.unwrapped
        low = torch.tensor(base_env.workspace_low)
        high = torch.tensor(base_env.workspace_high)
        goal_xy_samples = []
        block_xy_samples = []
        goal_yaw_samples = []
        block_yaw_samples = []
        for seed in range(1234, 1266):
            env.reset(seed=seed)
            goal_xy_samples.append(base_env.goal_tee.pose.p[0, :2].clone())
            block_xy_samples.append(base_env.tee.pose.p[0, :2].clone())
            goal_yaw_samples.append(
                base_env.quat_to_z_euler(base_env.goal_tee.pose.q)[0].clone()
            )
            block_yaw_samples.append(
                base_env.quat_to_z_euler(base_env.tee.pose.q)[0].clone()
            )
        goal_xy = torch.stack(goal_xy_samples)
        block_xy = torch.stack(block_xy_samples)
        goal_yaw = torch.stack(goal_yaw_samples)
        block_yaw = torch.stack(block_yaw_samples)

        assert torch.all(goal_xy >= low)
        assert torch.all(goal_xy <= high)
        assert torch.all(block_xy >= low)
        assert torch.all(block_xy <= high)
        assert torch.var(goal_xy[:, 0]) > 1.0e-3
        assert torch.var(goal_xy[:, 1]) > 1.0e-3
        assert torch.var(block_xy[:, 0]) > 1.0e-3
        assert torch.var(block_xy[:, 1]) > 1.0e-3
        assert torch.var(goal_yaw) > 1.0
        assert torch.var(block_yaw) > 1.0
        assert torch.linalg.norm(goal_xy - block_xy, dim=1).mean() > 0.1
        torch.testing.assert_close(
            base_env.agent.robot.get_qpos(),
            torch.tensor([base_env.robot_reset_qpos]),
        )
    finally:
        env.close()


def test_symmetric_pusht_test_reset_aligns_stick_behind_centered_t() -> None:
    env = gym.make(
        "PushTSymmetricTest-v1",
        num_envs=1,
        obs_mode="state",
        control_mode="pd_joint_delta_pos",
        render_mode="rgb_array",
        sim_backend="physx_cpu",
    )
    try:
        env.reset(seed=10_000)
        base_env: PushTSymmetricTestEnv = env.unwrapped
        tcp = base_env.agent.tcp.pose.p[0]
        block = base_env.tee.pose.p[0]
        goal = base_env.goal_tee.pose.p[0]
        end_effector_marker = base_env.ee_goal_pos.pose.p[0]

        torch.testing.assert_close(block[:2], torch.tensor([-0.1, -0.05]))
        torch.testing.assert_close(goal[:2], block[:2])
        torch.testing.assert_close(tcp[1], block[1], atol=2.0e-5, rtol=0.0)
        assert tcp[0] < block[0] - 0.2
        torch.testing.assert_close(
            end_effector_marker[:2],
            tcp[:2],
            atol=2.0e-5,
            rtol=0.0,
        )
    finally:
        env.close()


def test_symmetric_pusht_test_allows_block_yaw_override() -> None:
    env = gym.make(
        "PushTSymmetricTest-v1",
        num_envs=1,
        obs_mode="state",
        control_mode="pd_joint_delta_pos",
        render_mode="rgb_array",
        sim_backend="physx_cpu",
        test_block_yaw=torch.pi / 2,
    )
    try:
        env.reset(seed=10_000)
        base_env: PushTSymmetricTestEnv = env.unwrapped

        torch.testing.assert_close(
            base_env.quat_to_z_euler(base_env.tee.pose.q),
            torch.tensor([torch.pi / 2]),
        )
        torch.testing.assert_close(
            base_env.quat_to_z_euler(base_env.goal_tee.pose.q),
            torch.zeros(1),
        )
    finally:
        env.close()


def test_symmetric_stackcube_test_uses_paper_geometry_and_white_table() -> None:
    env = gym.make(
        "StackCubeSymmetricTest-v1",
        num_envs=1,
        obs_mode="state",
        control_mode="pd_joint_delta_pos",
        render_mode="rgb_array",
        sim_backend="physx_cpu",
    )
    try:
        env.reset(seed=10_000)
        base_env: StackCubeSymmetricTestEnv = env.unwrapped

        assert isinstance(base_env.table_scene, WhiteTableSceneBuilder)
        torch.testing.assert_close(
            base_env.cubeA.pose.p[0],
            torch.tensor([0.0, -0.35, 0.02]),
        )
        torch.testing.assert_close(
            base_env.cubeB.pose.p[0],
            torch.tensor([0.0, 0.35, 0.02]),
        )
    finally:
        env.close()


def test_symmetric_stackcube_supports_headless_training_backend() -> None:
    env = gym.make(
        "StackCubeSymmetricTrain-v1",
        num_envs=1,
        obs_mode="state",
        control_mode="pd_joint_delta_pos",
        render_mode=None,
        sim_backend="physx_cpu",
        render_backend="none",
    )
    try:
        env.reset(seed=1)
        assert type(env.unwrapped.table_scene) is TableSceneBuilder
    finally:
        env.close()


@pytest.mark.parametrize(
    "config_path, task_id",
    [
        (
            "config/maniskill/pusht/da_reppo.yaml",
            "PushTTruDiTrain-v1",
        ),
        (
            "config/maniskill/stackcube/da_reppo.yaml",
            "StackCubeSymmetricTrain-v1",
        ),
    ],
)
def test_symmetric_configs_use_conservative_learning_rate(
    config_path: str,
    task_id: str,
) -> None:
    config = yaml.safe_load(pathlib.Path(config_path).read_text(encoding="utf-8"))["runner"]

    assert config["env"]["task_id"] == task_id
    assert config["algorithm"]["learning_rate"] == pytest.approx(3.0e-4)
    if task_id == "StackCubeSymmetricTrain-v1":
        assert config["env"]["sample_stacking_order"] is False


def test_runtime_restore_accepts_buffers_created_during_inference_rollout() -> None:
    from examples.training_utils import build_env, load_train_cfg

    cfg = load_train_cfg(pathlib.Path('config/maniskill/stackcube/da_reppo.yaml'))
    cfg['env'].update(num_envs=1, max_episode_length=2)
    env, close, _ = build_env('auto', cfg, 'cpu')
    try:
        with torch.inference_mode():
            for _ in range(3):
                env.step(torch.zeros((1, env.num_actions)))
        state = env.training_state_dict()
        observations = env.get_observations().clone()
        # Resume is invoked by learn() outside its inference rollout context.
        assert not torch.is_inference_mode_enabled()
        env.load_training_state_dict(state)
        for key, value in observations.items():
            torch.testing.assert_close(env.get_observations()[key], value, rtol=0, atol=0)
        torch.testing.assert_close(env.episode_length_buf, state['elapsed_steps'])
        with torch.inference_mode():
            _, reward, _, _ = env.step(torch.zeros((1, env.num_actions)))
        assert torch.isfinite(reward).all()
    finally:
        close()
