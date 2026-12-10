"""Model-level audio+text inference and zero-CPU-fallback test for Gemma 4 Unified."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from test_multimodal import _load_processor_with_stub

TEST_DIR = Path(__file__).resolve().parent


class Gemma4UnifiedAudioInferTest(unittest.TestCase):
    def test_audio_waveform_packing_is_encoder_free(self):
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
            {
                "input_ids": torch.tensor([[2, 258881, 258881, 3]], dtype=torch.long),
                "input_features": torch.randn((1, 3, 640), dtype=torch.float32),
                "input_features_mask": torch.tensor([[True, True, False]]),
            },
            cfg,
        )
        self.assertEqual(len(packed["audio_values"]), 1)
        self.assertEqual(tuple(packed["audio_values"][0].shape), (2, 640))
        self.assertEqual(packed["audio_token_ranges"], [1, 3])

    def test_audio_device_inference_and_zero_cpu_fallback(self):
        checkpoint = os.environ.get("GEMMA4_UNIFIED_CHECKPOINT")
        if not checkpoint:
            self.skipTest("GEMMA4_UNIFIED_CHECKPOINT is not set")
        device = os.environ.get("GEMMA4_UNIFIED_DEVICE", "metax")
        reference = os.environ.get("GEMMA4_UNIFIED_MEDIA_REFERENCE")
        with tempfile.TemporaryDirectory() as tmp:
            if reference and Path(reference).is_file():
                out_json = Path(tmp) / "media_compare.json"
                cmd = [
                    sys.executable,
                    str(TEST_DIR / "compare_modalities.py"),
                    checkpoint,
                    str(out_json),
                    "--reference",
                    reference,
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
                self.assertTrue(report["cases"]["audio"]["match"])
            else:
                from compare_modalities import make_inputs
                from infinilm import _core
                from infinilm.cache import StaticKVCacheConfig
                from infinilm.infer_engine import GenerationConfig, InferEngine
                from infinilm.modeling_utils import load_model_state_dict_by_file
                from infinilm.processors.gemma4_unified_processor import (
                    pack_gemma4_unified_inputs,
                )

                cfg = json.loads((Path(checkpoint) / "config.json").read_text())
                inputs = dict(make_inputs(Path(checkpoint)))["audio"]
                native = pack_gemma4_unified_inputs(inputs, cfg)
                engine = InferEngine(
                    checkpoint,
                    device=_core.device(device),
                    attention_backend="static-attn",
                    cache_config=StaticKVCacheConfig(
                        max_batch_size=1, max_cache_len=inputs.input_ids.shape[1] + 8
                    ),
                )
                load_model_state_dict_by_file(engine, checkpoint, engine.dtype)
                output = engine.generate(
                    generation_config=GenerationConfig(
                        max_new_tokens=8, top_k=1, top_p=1.0
                    ),
                    **native,
                )
                self.assertGreater(len(output), 0)


if __name__ == "__main__":
    unittest.main()
