# Step 0 of #1754: `wan2-1.py`, run by the oracle, against diffusers' Wan2.1 reference.
#
# A tiny `WanTransformer3DModel` (every weight perturbed, so no default init hides a path) runs
# in float32; the oracle runs the DSL files in float64 over the same weights. A structural error
# moves the output by its own size; float32 rounding moves it by ~1e-6 of it. The gate is a
# relative max error of 1e-4.
#
#   python -m unittest discover -s crates/models/arch/next -v
#
# Needs torch and diffusers (CI pins both in the `world-models-oracle` job).
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import oracle  # noqa: E402

from diffusers import FlowMatchEulerDiscreteScheduler, WanTransformer3DModel  # noqa: E402

TOLERANCE = 1e-4

TINY = dict(
    patch_size=(1, 2, 2),
    num_attention_heads=2,
    attention_head_dim=12,
    in_channels=4,
    out_channels=4,
    text_dim=16,
    freq_dim=32,
    ffn_dim=40,
    num_layers=2,
    cross_attn_norm=True,
    eps=1e-6,
    rope_max_seq_len=64,
)
# The published scheduler config's facts (`flow_shift`, `num_train_timesteps`), at their values.
SCHEDULER = dict(num_train_timesteps=1000, flow_shift=3.0)
WORKLOAD = dict(sample_steps=4, guidance_scale=5.0, text_len=7, latent_frames=3, latent_height=4, latent_width=6)


def rel_err(got, want):
    return ((got - want.to(got.dtype)).abs().max() / want.abs().max()).item()


class WanParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        model = WanTransformer3DModel(**TINY).eval()
        with torch.no_grad():
            for p in model.parameters():
                p.add_(0.1 * torch.randn_like(p))
        cls.model = model
        bound = oracle.bounds("wan2-1", {"transformer": dict(model.config), "scheduler": SCHEDULER}, WORKLOAD)
        cls.dsl = oracle.load("wan2-1", bound, model.state_dict())
        cls.scheduler = FlowMatchEulerDiscreteScheduler(
            num_train_timesteps=SCHEDULER["num_train_timesteps"], shift=SCHEDULER["flow_shift"]
        )
        w = WORKLOAD
        cls.noise = torch.randn(TINY["in_channels"], w["latent_frames"], w["latent_height"], w["latent_width"])
        cls.prompt = torch.randn(w["text_len"], TINY["text_dim"])
        cls.negative = torch.randn(w["text_len"], TINY["text_dim"])

    def reference(self, x, t, text):
        with torch.no_grad():
            return self.model(hidden_states=x[None], timestep=t[None], encoder_hidden_states=text[None]).sample[0]

    def test_sigmas_are_the_schedulers(self):
        self.scheduler.set_timesteps(WORKLOAD["sample_steps"])
        self.assertLess(rel_err(self.dsl.SIGMAS, self.scheduler.sigmas), 1e-6)

    def test_dit_matches_every_step(self):
        self.scheduler.set_timesteps(WORKLOAD["sample_steps"])
        for step, t in enumerate(self.scheduler.timesteps):
            with self.subTest(step=step):
                want = self.reference(self.noise, t, self.prompt)
                got = self.dsl.dit(self.noise, step, self.prompt)
                self.assertLess(rel_err(got, want), TOLERANCE)

    def test_guided_loop_matches(self):
        """WanPipeline's denoising loop (guidance, then the scheduler's step), on the Euler
        scheduler: the published UniPC solver is a later pipeline over the same DiT."""
        self.scheduler.set_timesteps(WORKLOAD["sample_steps"])
        latents = self.noise.clone()
        g = WORKLOAD["guidance_scale"]
        for t in self.scheduler.timesteps:
            cond = self.reference(latents, t, self.prompt)
            uncond = self.reference(latents, t, self.negative)
            latents = self.scheduler.step(uncond + g * (cond - uncond), t, latents).prev_sample
        got = self.dsl.text_to_video(self.prompt, self.negative, self.noise)
        self.assertLess(rel_err(got, latents), TOLERANCE)

    def test_a_declared_shape_is_checked(self):
        with self.assertRaises(ValueError):
            self.dsl.dit(self.noise[:, :2], 0, self.prompt)


if __name__ == "__main__":
    unittest.main()
