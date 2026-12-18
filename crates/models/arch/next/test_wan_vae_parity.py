# `wan-vae.py`, run by the oracle, against diffusers' `AutoencoderKLWan.decode`.
#
# A tiny Wan2.1 VAE (the published block structure at base_dim 8; every weight perturbed, so no
# default init hides a path) decodes in float32 through its own per-frame feature cache; the
# oracle runs the DSL files in float64 over the same weights, decoding the whole clip at once.
# The gate is a relative max error of 1e-4. The decoder's last convolution is scaled down so
# some pixels reach the final clamp's [-1, 1] (the clamp is exercised) but most don't (a clamped
# pixel hides any error upstream of it).
#
#   python -m unittest discover -s crates/models/arch/next -v
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import oracle  # noqa: E402

from diffusers import AutoencoderKLWan  # noqa: E402

TOLERANCE = 1e-4

TINY = dict(
    base_dim=8,
    z_dim=4,
    num_res_blocks=2,
    latents_mean=[-0.7571, -0.7089, -0.9113, 0.1075],
    latents_std=[2.8184, 1.4541, 2.3275, 2.6558],
)
WORKLOAD = dict(latent_frames=3, latent_height=3, latent_width=5)


def rel_err(got, want):
    return ((got - want.to(got.dtype)).abs().max() / want.abs().max()).item()


class WanVaeParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        vae = AutoencoderKLWan(**TINY).eval()
        with torch.no_grad():
            for p in vae.parameters():
                p.add_(0.1 * torch.randn_like(p))
            vae.decoder.conv_out.weight.mul_(0.5)
        cls.vae = vae
        bound = oracle.bounds("wan-vae", {"vae": dict(vae.config)}, WORKLOAD)
        cls.dsl = oracle.load("wan-vae", bound, vae.state_dict())
        w = WORKLOAD
        cls.latents = torch.randn(TINY["z_dim"], w["latent_frames"], w["latent_height"], w["latent_width"])

    def reference(self, z):
        with torch.no_grad():
            return self.vae.decode(z[None]).sample[0]

    def test_decode_matches(self):
        want = self.reference(self.latents)
        got = self.dsl.decode(self.latents)
        f, h, w = (WORKLOAD[k] for k in ("latent_frames", "latent_height", "latent_width"))
        self.assertEqual(tuple(want.shape), (3, 1 + 4 * (f - 1), 8 * h, 8 * w))
        clamped = (want.abs() == 1).double().mean().item()
        self.assertTrue(0 < clamped < 0.25, f"{clamped:.1%} of the pixels clamped")
        self.assertLess(rel_err(got, want), TOLERANCE)

    def test_pipeline_unnormalises_then_decodes(self):
        """WanPipeline's decode step: latents / (1 / std) + mean, then `vae.decode`."""
        c = self.vae.config
        mean = torch.tensor(c.latents_mean).view(-1, 1, 1, 1)
        inv_std = 1.0 / torch.tensor(c.latents_std).view(-1, 1, 1, 1)
        want = self.reference(self.latents / inv_std + mean)
        got = self.dsl.latents_to_video(self.latents)
        self.assertLess(rel_err(got, want), TOLERANCE)

    def test_a_declared_shape_is_checked(self):
        with self.assertRaises(ValueError):
            self.dsl.decode(self.latents[:, :2])


if __name__ == "__main__":
    unittest.main()
