import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import train
from benchmark import load_checkpoint


class TestTraining(unittest.TestCase):
    def test_checkpoint_compatibility_and_mismatch(self):
        settings = {"alpha": 0.25, "rho": 0.4, "eps": 0.001}
        expected = {"settings": settings, "manifest": "original"}
        legacy = {**settings, "full": False}
        ck = {
            "config": {**expected, "settings": legacy},
            "optimizer": {"param_groups": [legacy.copy()]},
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            torch.save(ck, root / "latest.pt")
            self.assertEqual(load_checkpoint(root, expected), ck)
            with self.assertRaisesRegex(ValueError, "configuration mismatch"):
                load_checkpoint(root, {**expected, "manifest": "different"})
            ck["optimizer"]["param_groups"][0]["rho"] = 0.3
            torch.save(ck, root / "latest.pt")
            with self.assertRaisesRegex(ValueError, "settings mismatch"):
                load_checkpoint(root, expected)

    def test_resume_matches_continuous_training(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            splits = {}
            for name in ("train", "validation"):
                tokens = np.arange(256, dtype="<u2") % 16
                tokens.tofile(root / f"{name}.bin")
                splits[name] = {"tokens": len(tokens)}
            (root / "manifest.json").write_text(json.dumps({"vocab": 16, "splits": splits}))

            def run(name, steps, *args):
                cmd = [
                    "train.py",
                    "--data",
                    tmp,
                    "--out",
                    str(root / name),
                    "--device",
                    "cpu",
                    "--precision",
                    "fp32",
                    "--steps",
                    str(steps),
                    "--width",
                    "8",
                    "--heads",
                    "1",
                    "--layers",
                    "1",
                    "--context",
                    "8",
                    "--batch",
                    "2",
                    "--accum",
                    "2",
                    "--eval-batches",
                    "1",
                    "--eval-every",
                    "2",
                    *args,
                ]
                with patch.object(sys, "argv", cmd):
                    train.main()
                return torch.load(root / name / "latest.pt", map_location="cpu", weights_only=True)

            continuous = run("full", 4)
            run("split", 2)
            with self.assertRaisesRegex(ValueError, "mismatch"):
                run("split", 4, "--resume", "--rho", "0.3")
            resumed = run("split", 4, "--resume")
            self.assertEqual(continuous["data_rng"], resumed["data_rng"])
            self.assertEqual(continuous["optimizer"], resumed["optimizer"])
            self.assertEqual(continuous["history"][-1]["val_ce"], resumed["history"][-1]["val_ce"])
            for name, weight in continuous["model"].items():
                self.assertTrue(torch.equal(weight, resumed["model"][name]))
