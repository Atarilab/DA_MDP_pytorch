from __future__ import annotations

import unittest

import torch

from rsl_rl.algorithms import DMERLMaxEntWPO
from rsl_rl.networks import TanhNormal


class TanhSampleLogProbTest(unittest.TestCase):
    def test_paired_rsample_is_finite_at_float32_saturation(self) -> None:
        torch.manual_seed(11)
        distribution = TanhNormal(
            torch.full((2, 1), 100.0),
            torch.ones(2, 1),
            action_lower_bound=-2.0,
            action_upper_bound=4.0,
        )

        actions, log_prob = distribution.rsample_and_log_prob(torch.Size([4]))

        self.assertTrue(torch.equal(actions, torch.full_like(actions, 4.0)))
        self.assertTrue(torch.isfinite(log_prob).all())

    def test_paired_rsample_preserves_parameter_gradients(self) -> None:
        loc = torch.tensor([[20.0]], requires_grad=True)
        log_scale = torch.tensor([[0.2]], requires_grad=True)
        distribution = TanhNormal(loc, log_scale.exp())

        actions, log_prob = distribution.rsample_and_log_prob(torch.Size([3]))
        (actions.sum() + log_prob.sum()).backward()

        self.assertIsNotNone(loc.grad)
        self.assertIsNotNone(log_scale.grad)
        self.assertTrue(torch.isfinite(loc.grad).all())
        self.assertTrue(torch.isfinite(log_scale.grad).all())

    def test_regular_sample_then_log_prob_reuses_retained_latent(self) -> None:
        loc = torch.full((1,), 100.0)
        scale = torch.ones(1)

        torch.manual_seed(17)
        cached_distribution = TanhNormal(loc, scale)
        cached_action = cached_distribution.rsample()
        cached_log_prob = cached_distribution.log_prob(cached_action)

        torch.manual_seed(17)
        paired_distribution = TanhNormal(loc, scale)
        paired_action, paired_log_prob = paired_distribution.rsample_and_log_prob()

        self.assertTrue(torch.equal(cached_action, paired_action))
        self.assertTrue(torch.equal(cached_log_prob, paired_log_prob))

    def test_non_reparameterized_sample_reuses_retained_latent(self) -> None:
        loc = torch.full((1,), 100.0)
        scale = torch.ones(1)

        torch.manual_seed(19)
        cached_distribution = TanhNormal(loc, scale)
        cached_action = cached_distribution.sample()
        cached_log_prob = cached_distribution.log_prob(cached_action)

        torch.manual_seed(19)
        paired_distribution = TanhNormal(loc, scale)
        paired_action, paired_log_prob = paired_distribution.sample_and_log_prob()

        self.assertTrue(torch.equal(cached_action, paired_action))
        self.assertTrue(torch.equal(cached_log_prob, paired_log_prob))


    def test_dmerl_uses_retained_latent_for_entropy_and_score_actions(self) -> None:
        algorithm = DMERLMaxEntWPO.__new__(DMERLMaxEntWPO)
        algorithm.num_wpo_action_samples = 4
        distribution = TanhNormal(
            torch.full((2, 1), 100.0),
            torch.ones(2, 1),
        )

        actions, entropy, pre_tanh = algorithm._sample_score_actions_and_entropy(
            distribution
        )

        self.assertEqual(actions.shape, torch.Size([4, 2, 1]))
        self.assertIsNotNone(pre_tanh)
        self.assertTrue(torch.equal(actions, torch.ones_like(actions)))
        self.assertTrue(torch.isfinite(entropy).all())



if __name__ == "__main__":
    unittest.main()
