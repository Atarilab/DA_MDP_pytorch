from __future__ import annotations

import unittest

from rsl_rl.algorithms.config_validation import (
    validate_critic_reward_normalization,
)
from rsl_rl.runners import OnPolicyRunner


class _ObservationForbiddenEnvironment:
    def get_observations(self):
        raise AssertionError(
            "Invalid critic/reward configuration must fail before querying "
            "the environment."
        )


class CriticRewardNormalizationValidationTest(unittest.TestCase):
    def test_hl_gauss_rejects_reward_normalization(self) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "HL-Gauss critic loss cannot be combined",
        ):
            validate_critic_reward_normalization("hl_gauss", True)

    def test_other_combinations_remain_valid(self) -> None:
        for critic_loss_type, normalize_rewards in (
            ("hl_gauss", False),
            ("mse", False),
            ("mse", True),
            (None, True),
        ):
            with self.subTest(
                critic_loss_type=critic_loss_type,
                normalize_rewards=normalize_rewards,
            ):
                validate_critic_reward_normalization(
                    critic_loss_type,
                    normalize_rewards,
                )

    def test_runner_rejects_invalid_pair_before_environment_setup(self) -> None:
        train_cfg = {
            "policy": {},
            "algorithm": {
                "critic_loss_type": "hl_gauss",
                "normalize_rewards": True,
            },
        }

        with self.assertRaisesRegex(
            ValueError,
            "HL-Gauss critic loss cannot be combined",
        ):
            OnPolicyRunner(
                env=_ObservationForbiddenEnvironment(),
                train_cfg=train_cfg,
                log_dir=None,
            )


if __name__ == "__main__":
    unittest.main()
