import tempfile
import unittest

import torch

from model import GPT, GPTConfig
from tracking import ExperimentTracker


class XSATest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.config = GPTConfig(
            block_size=16,
            vocab_size=64,
            n_layer=2,
            n_head=2,
            n_embd=16,
            head_dim=8,
            dropout=0.0,
            bias=False,
            rope=True,
            post_embed_ln=True,
            use_xsa=True,
            xsa_alpha=1.0,
        )

    def test_forward_with_stats(self):
        model = GPT(self.config)
        idx = torch.randint(0, self.config.vocab_size, (2, 8))
        logits, loss, stats = model(idx, idx, return_stats=True)
        self.assertEqual(logits.shape, (2, 8, self.config.vocab_size))
        self.assertIsNotNone(loss)
        self.assertEqual(len(stats["layers"]), self.config.n_layer)
        self.assertLess(abs(stats["cos_z_vi_mean"]), 2e-2)

    def test_soft_xsa_alpha_zero_matches_baseline(self):
        base_config = GPTConfig(**{**self.config.__dict__, "use_xsa": False, "xsa_alpha": 0.0})
        alpha_zero_config = GPTConfig(**{**self.config.__dict__, "use_xsa": True, "xsa_alpha": 0.0})
        base_model = GPT(base_config)
        alpha_zero_model = GPT(alpha_zero_config)
        alpha_zero_model.load_state_dict(base_model.state_dict())
        idx = torch.randint(0, self.config.vocab_size, (2, 8))
        base_logits, _ = base_model(idx, idx)
        alpha_logits, _ = alpha_zero_model(idx, idx)
        self.assertTrue(torch.allclose(base_logits, alpha_logits, atol=1e-6))

    def test_checkpoint_roundtrip(self):
        model = GPT(self.config)
        idx = torch.randint(0, self.config.vocab_size, (2, 8))
        logits_before, _ = model(idx, idx)
        with tempfile.NamedTemporaryFile(suffix=".pt") as tmp:
            torch.save({"model": model.state_dict(), "model_args": self.config.__dict__}, tmp.name)
            checkpoint = torch.load(tmp.name, map_location="cpu")
            restored = GPT(GPTConfig(**checkpoint["model_args"]))
            restored.load_state_dict(checkpoint["model"])
        logits_after, _ = restored(idx, idx)
        self.assertTrue(torch.allclose(logits_before, logits_after, atol=1e-6))

    def test_tracker_resume_appends_existing_history(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tracker = ExperimentTracker(
                config={"foo": "bar"},
                out_dir=tmpdir,
                master_process=True,
                cwd=".",
            )
            tracker.add_train_curve_point({"iter": 10, "val_loss": 1.23})
            tracker.add_diagnostics({"iter": 10, "summary": {"diag_attn_mean": 0.1}, "layers": []})

            resumed = ExperimentTracker(
                config={"foo": "bar"},
                out_dir=tmpdir,
                master_process=True,
                cwd=".",
                resume=True,
            )
            resumed.add_train_curve_point({"iter": 20, "val_loss": 1.11})
            resumed.add_diagnostics({"iter": 20, "summary": {"diag_attn_mean": 0.2}, "layers": []})

            self.assertEqual(len(resumed.history), 2)
            self.assertEqual(resumed.history[0]["iter"], 10)
            self.assertEqual(resumed.history[1]["iter"], 20)
            self.assertEqual(len(resumed.diagnostics), 2)
            self.assertEqual(resumed.diagnostics[0]["iter"], 10)
            self.assertEqual(resumed.diagnostics[1]["iter"], 20)


if __name__ == "__main__":
    unittest.main()
