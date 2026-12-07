"""Unit tests for Landscape GPT core invariants, transfer, and dashboard isolation."""

from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from landscape_gpt.dashboard.server import PROJECT, Dashboard
from landscape_gpt.inference import complete
from training.model import ImageTokenizer, LandscapeGPT, Preset, preset_for
from training.transfer import expand_full_model


class ImageTokenizerInvarianceTests(unittest.TestCase):
    def test_encode_image_independent_halves_right_and_bottom(self):
        torch.manual_seed(0)
        tokenizer = ImageTokenizer(width=32).eval()
        image = torch.rand(2, 3, 32, 32)
        half_tokens = 32 // ImageTokenizer.stride // 2

        # Right completion: left half is visible, right half is hidden.
        perturbed_right = image.clone()
        perturbed_right[:, :, :, 16:] = torch.rand_like(perturbed_right[:, :, :, 16:])
        tokens_orig_r = tokenizer.encode_image(image, direction="right")
        tokens_pert_r = tokenizer.encode_image(perturbed_right, direction="right")
        self.assertTrue(torch.equal(tokens_orig_r[:, :half_tokens], tokens_pert_r[:, :half_tokens]))

        perturbed_left = image.clone()
        perturbed_left[:, :, :, :16] = torch.rand_like(perturbed_left[:, :, :, :16])
        tokens_pert_l = tokenizer.encode_image(perturbed_left, direction="right")
        self.assertTrue(torch.equal(tokens_orig_r[:, half_tokens:], tokens_pert_l[:, half_tokens:]))

        # Bottom completion: top half is visible, bottom half is hidden.
        perturbed_bottom = image.clone()
        perturbed_bottom[:, :, 16:, :] = torch.rand_like(perturbed_bottom[:, :, 16:, :])
        tokens_orig_b = tokenizer.encode_image(image, direction="bottom")
        tokens_pert_b = tokenizer.encode_image(perturbed_bottom, direction="bottom")
        self.assertTrue(torch.equal(tokens_orig_b[:, :half_tokens], tokens_pert_b[:, :half_tokens]))

        perturbed_top = image.clone()
        perturbed_top[:, :, :16, :] = torch.rand_like(perturbed_top[:, :, :16, :])
        tokens_pert_t = tokenizer.encode_image(perturbed_top, direction="bottom")
        self.assertTrue(torch.equal(tokens_orig_b[:, half_tokens:], tokens_pert_t[:, half_tokens:]))


class LandscapeGPTCacheTests(unittest.TestCase):
    def test_sample_kv_cache_matches_uncached_forward(self):
        torch.manual_seed(1)
        preset = preset_for("mini", 32)
        model = LandscapeGPT(preset).eval()
        half_len = (model.side ** 2) // 2
        prefix = torch.randint(0, model.bos, (2, half_len))

        generator = torch.Generator(device="cpu").manual_seed(42)
        sampled = model.sample(prefix, temperature=1.0, top_k=1, generator=generator)

        # Compare against uncached greedy decoding with full forward() passes.
        bos = prefix.new_full((prefix.shape[0], 1), model.bos)
        seq = torch.cat((bos, prefix), dim=1)
        expected = []
        with torch.inference_mode():
            for _ in range(model.side ** 2 - half_len):
                logits, _ = model(seq)
                next_tok = logits[:, -1].argmax(dim=-1, keepdim=True)
                expected.append(next_tok)
                seq = torch.cat((seq, next_tok), dim=1)
        expected = torch.cat(expected, dim=1)
        self.assertTrue(torch.equal(sampled, expected))


class TransferTests(unittest.TestCase):
    def test_expand_full_model_preserves_logits_for_arbitrary_source_layers(self):
        torch.manual_seed(2)
        # Use 2 source layers -> 4 target layers to verify dynamic layer count (not hardcoded 10).
        small_preset = Preset(
            size=32, image_width=32, width=32, heads=4, layers=2,
            tokenizer_steps=10, gpt_steps=10, tokenizer_batch=2, gpt_batch=2, gpt_accumulation=1,
        )
        large_preset = Preset(
            size=32, image_width=32, width=64, heads=8, layers=4,
            tokenizer_steps=10, gpt_steps=10, tokenizer_batch=2, gpt_batch=2, gpt_accumulation=1,
        )
        source_model = LandscapeGPT(small_preset).eval()
        target_model = LandscapeGPT(large_preset).eval()
        expand_full_model(target_model, source_model.state_dict())

        ids = torch.randint(0, small_preset.size, (2, 16))
        with torch.inference_mode():
            source_logits, _ = source_model(ids)
            target_logits, _ = target_model(ids)
        self.assertTrue(torch.allclose(target_logits, source_logits, atol=1e-4, rtol=1e-4))


class DashboardIsolationAndCheckpointTests(unittest.TestCase):
    def test_dashboard_workspace_isolation(self):
        with tempfile.TemporaryDirectory() as td:
            workspace = Path(td)
            dashboard = Dashboard(workspace=workspace)
            self.assertEqual(dashboard.root, workspace.resolve())
            self.assertEqual(dashboard.jobs.root, dashboard.root)
            self.assertNotEqual(dashboard.jobs.root, PROJECT)

    def test_missing_image_tokenizer_raises_clear_error_and_cache_works(self):
        with tempfile.TemporaryDirectory() as td:
            workspace = Path(td)
            ckpt_dir = workspace / "runs" / "demo" / "gpt"
            ckpt_dir.mkdir(parents=True)
            ckpt_path = ckpt_dir / "last.pt"
            torch.save(
                {
                    "identity": {"stage": "gpt", "preset": "mini", "size": 32, "direction": "right"},
                    "model": {},
                    "step": 1,
                    "metrics": {"val_loss": 1.0},
                },
                ckpt_path,
            )
            dashboard = Dashboard(workspace=workspace)
            loaded1 = dashboard.load_cached_checkpoint(ckpt_path)
            loaded2 = dashboard.load_cached_checkpoint(ckpt_path)
            self.assertIs(loaded1, loaded2)

            img = Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8))
            with self.assertRaisesRegex(ValueError, "image_tokenizer"):
                complete(img, ckpt_path, 1, 1.0, 1, 42, torch.device("cpu"), checkpoint=loaded1)


if __name__ == "__main__":
    unittest.main()
