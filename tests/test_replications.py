#!/usr/bin/env python3
"""Verification & smoke tests for hermes-paper-replications."""

from __future__ import annotations

import importlib.util
import json
import math
import py_compile
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

try:
    import torch
    HAS_TORCH = True
except ModuleNotFoundError:
    HAS_TORCH = False


def _load(name: str, rel_path: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class StaticAndArtifactTests(unittest.TestCase):
    def test_all_python_scripts_compile(self):
        scripts = [
            "parity-cot/experiment.py",
            "parity-cot/plot_extra.py",
            "length-generalization/experiment.py",
            "length-generalization/plot.py",
            "length-generalization/plot_extra.py",
            "homa-triadic-attention/experiment.py",
            "homa-triadic-attention/long.py",
            "homa-triadic-attention/plot.py",
        ]
        for rel in scripts:
            py_compile.compile(str(REPO_ROOT / rel), doraise=True)

    def test_diagrams_render_and_outputs_exist(self):
        dot = shutil.which("dot")
        dots = sorted((REPO_ROOT / "diagrams").glob("*.dot"))
        self.assertGreaterEqual(len(dots), 4)
        for df in dots:
            self.assertTrue(df.with_suffix(".png").is_file(), f"missing PNG for {df.name}")
            self.assertTrue(df.with_suffix(".svg").is_file(), f"missing SVG for {df.name}")
            if dot:
                r = subprocess.run([dot, "-Tsvg", str(df), "-o", "/dev/null"], capture_output=True, text=True)
                self.assertEqual(r.returncode, 0, f"{df.name}: {r.stderr}")

    def test_committed_results_integrity(self):
        # 1. Parity CoT (36 runs, 0 failures)
        parity = json.loads((REPO_ROOT / "parity-cot/results.json").read_text(encoding="utf-8"))
        self.assertEqual(parity["failures"], 0)
        self.assertEqual(len(parity["runs"]), 36)
        direct_n64 = [r["curves"][-1]["acc"] for r in parity["runs"] if r["regime"] == "direct" and r["n"] == 64]
        cot_n64 = [r["curves"][-1]["acc_ans"] for r in parity["runs"] if r["regime"] == "cot_teacher" and r["n"] == 64]
        self.assertLess(sum(direct_n64) / len(direct_n64), 0.55)
        self.assertGreater(sum(cot_n64) / len(cot_n64), 0.95)

        # 2. Length generalization (18 runs)
        lg = json.loads((REPO_ROOT / "length-generalization/results.json").read_text(encoding="utf-8"))
        self.assertEqual(len(lg), 18)
        for entry in lg:
            self.assertIn("20", entry["acc"])
            self.assertIn("60", entry["acc"])

        # 3. HOMA triadic attention (24 short runs + 8 long runs)
        homa_short = json.loads((REPO_ROOT / "homa-triadic-attention/results_3000steps.json").read_text(encoding="utf-8"))
        self.assertEqual(len(homa_short), 24)
        for entry in homa_short:
            self.assertTrue(math.isfinite(entry["bal_acc"]))

        homa_long = json.loads((REPO_ROOT / "homa-triadic-attention/results_long.json").read_text(encoding="utf-8"))
        self.assertEqual(len(homa_long), 8)
        for entry in homa_long:
            self.assertTrue(math.isfinite(entry["bal_acc"]))


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed in this environment")
class TorchSmokeTests(unittest.TestCase):
    def test_parity_cot_buffer_registration_and_forward(self):
        mod = _load("parity_exp", "parity-cot/experiment.py")
        bits, y, chain = mod.make_dataset(n=8, k=4, size=16, seed=0)
        self.assertEqual(bits.shape, (16, 8))
        self.assertEqual(len(chain), 3)
        m = mod.OneLayerTransformer(n=8, T=0, d=16)
        self.assertIn("mask", dict(m.named_buffers()))
        out = m(bits)
        self.assertEqual(out.shape, (16,))

    def test_length_generalization_cpu_models(self):
        mod = _load("lg_exp", "length-generalization/experiment.py")
        g = torch.Generator().manual_seed(0)
        for pe in ("learned", "rope", "nope"):
            m = mod.LM(pe, d=32, h=2, L=1).to("cpu")
            seq, L = mod.sample("copy", 4, 5, 5, g)
            logits = m(seq.to("cpu")[:, :-1])
            self.assertEqual(logits.shape[0], 4)
            self.assertEqual(logits.shape[-1], mod.NV)

    def test_homa_match3_exactness_and_long_import_safe(self):
        homa_dir = str(REPO_ROOT / "homa-triadic-attention")
        sys.path.insert(0, homa_dir)
        try:
            mod = _load("homa_exp", "homa-triadic-attention/experiment.py")
            # Importing long.py must NOT run training at module scope
            long_mod = _load("homa_long", "homa-triadic-attention/long.py")
            self.assertTrue(callable(long_mod.run_long))

            # Verify make_batch matches brute-force triple-sum MATCH3 definition
            g = torch.Generator().manual_seed(7)
            x, y = mod.make_batch(4, 5, 11, g)
            x_cpu, y_cpu = x.to("cpu"), y.to("cpu")
            for b in range(4):
                vals = x_cpu[b].tolist()
                for i, xi in enumerate(vals):
                    expected = any((xi + xj + xz) % 11 == 0 for xj in vals for xz in vals)
                    self.assertEqual(bool(y_cpu[b, i].item()), expected)

            for kind in ("pairwise", "triadic", "homa"):
                net = mod.Net(kind, M=11, d=16).to("cpu")
                logits = net(x_cpu)
                self.assertEqual(logits.shape, (4, 5))
        finally:
            if homa_dir in sys.path:
                sys.path.remove(homa_dir)


if __name__ == "__main__":
    unittest.main()
