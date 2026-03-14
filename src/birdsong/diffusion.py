from __future__ import annotations

import math

import torch
import torch.nn as nn


def extract(values: torch.Tensor, timesteps: torch.Tensor, target_shape: torch.Size) -> torch.Tensor:
    out = values.gather(0, timesteps)
    while out.ndim < len(target_shape):
        out = out.unsqueeze(-1)
    return out


def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
    alpha_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alpha_cumprod = alpha_cumprod / alpha_cumprod[0]
    betas = 1.0 - (alpha_cumprod[1:] / alpha_cumprod[:-1])
    return betas.clamp(1e-4, 0.999).float()


class DiffusionScheduler(nn.Module):
    def __init__(self, timesteps: int = 1000) -> None:
        super().__init__()
        betas = cosine_beta_schedule(timesteps)
        alphas = 1.0 - betas
        alpha_cumprod = torch.cumprod(alphas, dim=0)
        alpha_cumprod_prev = torch.cat([torch.ones(1), alpha_cumprod[:-1]], dim=0)

        self.timesteps = timesteps
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_cumprod", alpha_cumprod)
        self.register_buffer("alpha_cumprod_prev", alpha_cumprod_prev)
        self.register_buffer("sqrt_alpha_cumprod", torch.sqrt(alpha_cumprod))
        self.register_buffer("sqrt_one_minus_alpha_cumprod", torch.sqrt(1.0 - alpha_cumprod))
        self.register_buffer("sqrt_recip_alphas", torch.sqrt(1.0 / alphas))
        self.register_buffer(
            "posterior_variance",
            betas * (1.0 - alpha_cumprod_prev) / (1.0 - alpha_cumprod),
        )

    def sample_timesteps(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.randint(0, self.timesteps, (batch_size,), device=device, dtype=torch.long)

    def q_sample(self, x_start: torch.Tensor, timesteps: torch.Tensor, noise: torch.Tensor | None = None) -> torch.Tensor:
        if noise is None:
            noise = torch.randn_like(x_start)
        return extract(self.sqrt_alpha_cumprod, timesteps, x_start.shape) * x_start + extract(
            self.sqrt_one_minus_alpha_cumprod, timesteps, x_start.shape
        ) * noise

    @torch.no_grad()
    def p_sample(
        self,
        model,
        x: torch.Tensor,
        timesteps: torch.Tensor,
        labels: torch.Tensor | None = None,
        guidance_scale: float = 1.0,
        null_label_idx: int | None = None,
    ) -> torch.Tensor:
        betas_t = extract(self.betas, timesteps, x.shape)
        sqrt_one_minus_alpha_cumprod_t = extract(self.sqrt_one_minus_alpha_cumprod, timesteps, x.shape)
        sqrt_recip_alphas_t = extract(self.sqrt_recip_alphas, timesteps, x.shape)
        if guidance_scale > 1.0 and labels is not None and null_label_idx is not None:
            cond_noise = model(x, timesteps, labels)
            uncond_labels = torch.full_like(labels, null_label_idx)
            uncond_noise = model(x, timesteps, uncond_labels)
            pred_noise = uncond_noise + guidance_scale * (cond_noise - uncond_noise)
        else:
            pred_noise = model(x, timesteps, labels)
        model_mean = sqrt_recip_alphas_t * (x - betas_t * pred_noise / sqrt_one_minus_alpha_cumprod_t)
        posterior_variance_t = extract(self.posterior_variance, timesteps, x.shape)
        noise = torch.randn_like(x)
        nonzero_mask = (timesteps != 0).float().view(-1, 1, 1, 1)
        return model_mean + nonzero_mask * torch.sqrt(torch.clamp(posterior_variance_t, min=1e-20)) * noise

    @torch.no_grad()
    def sample_loop(
        self,
        model,
        shape: tuple[int, int, int, int],
        device: torch.device,
        labels: torch.Tensor | None = None,
        seed: int | None = None,
        guidance_scale: float = 1.0,
        null_label_idx: int | None = None,
    ) -> torch.Tensor:
        if seed is not None:
            generator = torch.Generator(device=device.type)
            generator.manual_seed(seed)
            x = torch.randn(shape, device=device, generator=generator)
        else:
            x = torch.randn(shape, device=device)
        for step in reversed(range(self.timesteps)):
            t = torch.full((shape[0],), step, device=device, dtype=torch.long)
            x = self.p_sample(model, x, t, labels, guidance_scale=guidance_scale, null_label_idx=null_label_idx)
        return x.clamp(-1.0, 1.0)
