"""Model-level text-only inference and zero-CPU-fallback test for Gemma 4 Unified."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from test_multimodal import _load_processor_with_stub

TEST_DIR = Path(__file__).resolve().parent


class Gemma4UnifiedTextInferTest(unittest.TestCase):
    def test_text_only_packing_has_no_media_payloads(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch is required for tensor packing test")
        mod = _load_processor_with_stub()
        cfg = {
            "image_token_id": 258880,
            "audio_token_id": 258881,
            "video_token_id": 258884,
        }
        packed = mod.pack_gemma4_unified_inputs(
            {"input_ids": torch.tensor([[2, 100, 200, 3]], dtype=torch.long)}, cfg
        )
        self.assertEqual(packed["input_ids"].shape, (1, 4))
        self.assertNotIn("pixel_values", packed)
        self.assertNotIn("audio_values", packed)

    def test_text_only_device_inference_and_zero_cpu_fallback(self):
        checkpoint = os.environ.get("GEMMA4_UNIFIED_CHECKPOINT")
        if not checkpoint:
            self.skipTest("GEMMA4_UNIFIED_CHECKPOINT is not set")
        device = os.environ.get("GEMMA4_UNIFIED_DEVICE", "metax")
        reference = os.environ.get("GEMMA4_UNIFIED_TEXT_REFERENCE")
        with tempfile.TemporaryDirectory() as tmp:
            if reference and Path(reference).is_file():
                out_json = Path(tmp) / "text_compare.json"
                cmd = [
                    sys.executable,
                    str(TEST_DIR / "compare_text.py"),
                    checkpoint,
                    reference,
                    str(out_json),
                    "--device",
                    device,
                ]
                if os.environ.get("GEMMA4_UNIFIED_ENABLE_GRAPH", "0") == "1":
                    cmd.append("--enable-graph")
                if os.environ.get("GEMMA4_UNIFIED_PRE_TRANSPOSE", "0") == "1":
                    cmd.append("--pre-transpose")
                env = dict(os.environ, INFINI_OPS_TRACE_CALLS_DETAILED="1")
                proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                combined = proc.stdout + "\n" + proc.stderr
                self.assertIn("INFINI_OPS_TRACE_CALLS_DETAILED", combined)
                self.assertNotIn('"device": "cpu"', combined)
                report = json.loads(out_json.read_text())
                self.assertGreaterEqual(len(report["cases"]), 20)
                self.assertTrue(all(case["match"] for case in report["cases"]))
            else:
                from infinilm import _core
                from infinilm.cache import StaticKVCacheConfig
                from infinilm.infer_engine import GenerationConfig, InferEngine
                from infinilm.modeling_utils import load_model_state_dict_by_file
                from transformers import AutoTokenizer

                tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
                prompt = tok.apply_chat_template(
                    [{"role": "user", "content": "What is the capital of France?"}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                ids = tok(prompt, add_special_tokens=False)["input_ids"]
                engine = InferEngine(
                    checkpoint,
                    device=_core.device(device),
                    attention_backend="static-attn",
                    cache_config=StaticKVCacheConfig(
                        max_batch_size=1, max_cache_len=len(ids) + 8
                    ),
                )
                load_model_state_dict_by_file(engine, checkpoint, engine.dtype)
                output = engine.generate(
                    _core.from_list([ids], dtype=_core.int64),
                    GenerationConfig(max_new_tokens=8, top_k=1, top_p=1.0),
                )
                self.assertGreater(len(output), 0)


if __name__ == "__main__":
    unittest.main()
