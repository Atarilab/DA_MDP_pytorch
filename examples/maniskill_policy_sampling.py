"""Explicit, correctly labelled Gaussian and diffusion evaluation sampling."""


def resolve_sampling(policy, mode="auto"):
    diffusion = hasattr(policy, "diffusion")
    if mode == "auto":
        return "ode" if diffusion else "gaussian"
    allowed = ("ode", "sde", "gaussian_mean", "beta_mean") if diffusion else ("gaussian", "mean")
    if mode not in allowed:
        raise ValueError(f"Sampling mode {mode!r} is not valid for this policy; choose {allowed}.")
    return mode


def sample_action(policy, observations, mode="auto", *, use_prior_mean=False):
    mode = resolve_sampling(policy, mode)
    if mode == "gaussian":
        if use_prior_mean:
            raise ValueError("Gaussian policies have no diffusion prior; use sampling='mean'.")
        return policy.act(observations)
    if mode == "mean":
        return policy.act_inference(observations)
    return policy.act_inference(observations, diffusion_sampler=mode, use_prior_mean=use_prior_mean)
