"""Offline tests: no CUDA driver, model, remote machine or network needed."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import preflight8 as pf
from model8 import _ARCH


class TestPreflight(unittest.TestCase):
    def setUp(self):
        quiet = patch.object(pf, "print", create=True)
        quiet.start()
        self.addCleanup(quiet.stop)

    @patch.dict(os.environ, {"ENTROPY_DIRECT": "1", "CUDA_VISIBLE_DEVICES": "4,3,2,1"}, clear=True)
    @patch.object(pf.sys, "platform", "linux")
    def test_choose_visible_and_idle(self):
        visible = json.dumps(["GPU-b", "GPU-c", "GPU-d", "GPU-e"])
        info = "\n".join([
            "GPU-a, 0, NVIDIA H200, 141312, 8, 0, Default, Disabled",
            "GPU-b, 1, NVIDIA H200, 141312, 8, 0, Default, Disabled",
            "GPU-c, 2, NVIDIA GeForce RTX 3090, 24576, 8, 0, Default, [N/A]",
            "GPU-d, 3, NVIDIA RTX A5000, 24576, 3000, 98, Default, [N/A]",
            "GPU-e, 4, NVIDIA A100, 80000, 8, 0, Default, Disabled"])
        with patch.object(pf, "_run", side_effect=[visible, info, "GPU-b, 332", '["GPU-c"]']):
            self.assertEqual(pf.select_gpu(), "GPU-c")
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "3")
        with patch.object(pf, "_run", side_effect=['["GPU-c"]', info, "", '["GPU-d"]']):
            with self.assertRaisesRegex(RuntimeError, "map selected"):
                pf.select_gpu()

    @patch.object(pf.sys, "platform", "linux")
    def test_scheduler_and_mask_guards(self):
        for env in ({}, {"ENTROPY_DIRECT": "1", "SLURM_JOB_ID": "1"},
                    {"ENTROPY_DIRECT": "1", "CUDA_VISIBLE_DEVICES": ""},
                    {"ENTROPY_DIRECT": "1", "CUDA_VISIBLE_DEVICES": "MIG-a"}):
            with self.subTest(env=env), patch.dict(os.environ, env, clear=True):
                with patch.object(pf, "_inventory") as probe:
                    with self.assertRaises(RuntimeError):
                        pf.select_gpu()
                    probe.assert_not_called()

    @patch.dict(os.environ, {"SLURM_JOB_ID": "9", "CUDA_VISIBLE_DEVICES": "2,0"}, clear=True)
    @patch.object(pf.sys, "platform", "linux")
    def test_assigned_gpu(self):
        info = ("GPU-b, 0, NVIDIA H200, 141312, 8, 0, Default, Disabled\n"
                "GPU-a, 2, NVIDIA RTX A5000, 24576, 8, 0, Default, [N/A]")
        with patch.object(pf, "_run", side_effect=['["GPU-a","GPU-b"]', info, "", '["GPU-b"]']):
            self.assertEqual(pf.select_gpu(), "GPU-b")
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "0")
        with patch.object(pf, "_inventory", return_value=[]):
            with self.assertRaises(RuntimeError):
                pf.select_gpu()

    @patch.dict(os.environ, {"QWEN8B_OFFLINE": "1"}, clear=True)
    def test_offline(self):
        with patch.object(pf, "_local_paths", return_value=[]):
            with self.assertRaises(FileNotFoundError):
                pf.resolve_model()

    def test_structure_and_truncation(self):
        expected = pf._shapes()
        self.assertEqual(len(expected), 399)
        self.assertEqual(expected["model.layers.35.self_attn.q_norm.weight"], [128])
        with TemporaryDirectory() as folder:
            root = Path(folder)
            cfg = dict(_ARCH, max_position_embeddings=40960, head_dim=128,
                       intermediate_size=12288, tie_word_embeddings=False)
            for name in ("config.json", "tokenizer_config.json", "tokenizer.json"):
                (root / name).write_text(json.dumps(cfg))
            key = "model.norm.weight"
            name = "model-00001-of-00001.safetensors"
            (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {key: name}}))
            head = json.dumps({key: dict(dtype="BF16", data_offsets=[0, 8192], shape=[4096])}).encode()
            header = len(head).to_bytes(8, "little") + head
            (root / name).write_bytes(header + bytes(8192))
            with self.assertRaisesRegex(ValueError, "parameter names"):
                pf.resolve_model(root)
            with patch.object(pf, "_shapes", return_value={key: [4096]}):
                self.assertEqual(pf.resolve_model(root), str(root.resolve()))
                (root / name).write_bytes(header)
                with self.assertRaisesRegex(ValueError, "truncated"):
                    pf.resolve_model(root)
            cfg["quantization_config"] = {"bits": 4}
            (root / "config.json").write_text(json.dumps(cfg))
            with self.assertRaisesRegex(ValueError, "unquantized"):
                pf.resolve_model(root)


if __name__ == "__main__":
    unittest.main()
