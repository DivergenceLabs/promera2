# Adapted from Boltz (https://github.com/jwohlwend/boltz), MIT License; see NOTICE.
import numpy as np
import torch

from ..utils.geometry import weighted_rigid_align


def noise_level(t, cfg):
    """Noise level at time t (Karras et al. 2022): sigma_max at t = 0 and sigma_min at t = 1, times sigma_data."""
    p = cfg.rho
    sigma_max = cfg.sigma_max * cfg.sigma_data
    sigma_min = cfg.sigma_min * cfg.sigma_data
    return (sigma_min ** (1 / p) + (1 - t) * (sigma_max ** (1 / p) - sigma_min ** (1 / p))) ** p


def sample_edm(denoise, atom_mask, samples, cfg, steps):
    """Stochastic EDM sampler. Each step from noise level t to s adds noise up to t_hat, denoises, aligns the
    noisy coordinates to the prediction and steps along the denoising direction.

    ``denoise(coords, sigma)`` returns the noisy coordinates as it placed them and its prediction; ``atom_mask``
    is (1, atoms). Returns the final coordinates (samples, atoms, 3) and the aligned noisy coordinates of every step.
    """
    shape = (samples * atom_mask.shape[0], atom_mask.shape[1], 3)
    x = noise_level(0, cfg) * torch.randn(shape, device=atom_mask.device)
    sigma = noise_level(0, cfg) * torch.ones(shape[0], device=atom_mask.device)
    noisy = []
    times = np.linspace(0, 1, steps + 1)
    for t, s in zip(times[:-1], times[1:]):
        t, s = noise_level(t, cfg), noise_level(s, cfg)
        gamma = cfg.gamma_0 if s > cfg.gamma_min else 0
        t_hat = t * (gamma + 1)
        x += cfg.noise_scale * np.sqrt(t_hat**2 - t**2) * torch.randn_like(x)
        sigma[:] = t_hat

        x, x0 = denoise(x, sigma)
        # As in Boltz: align the noisy coordinates onto the denoised ones before the step.
        with torch.autocast("cuda", enabled=False):
            x = weighted_rigid_align(x.float(), x0.float(), atom_mask.float(), atom_mask.float())
        delta = (x0 - x) / sigma[..., None, None]
        dt = sigma - s
        noisy.append(x)
        x = x + cfg.step_scale * dt[..., None, None] * delta
    return x, noisy
