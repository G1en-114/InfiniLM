"""Configuration parsing and architectural isolation tests for Gemma 4 Unified."""

import importlib.util
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from test_multimodal import (
    _LOADED_PROCESSOR_MODULES,
    REPO_ROOT,
    _load_processor_with_stub,
    _stub_modules,
)


def _sample_12b_unified_config():
    layer_types = [
        "full_attention" if (i + 1) % 6 == 0 else "sliding_attention" for i in range(48)
    ]
    return {
        "model_type": "gemma4_unified",
        "image_token_id": 258880,
        "audio_token_id": 258881,
        "video_token_id": 258884,
        "text_config": {
            "model_type": "gemma4_unified_text",
            "hidden_size": 3840,
            "intermediate_size": 15360,
            "num_hidden_layers": 48,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "head_dim": 256,
            "global_head_dim": 512,
            "sliding_window": 1024,
            "max_position_embeddings": 262144,
            "vocab_size": 262144,
            "attention_k_eq_v": True,
            "use_bidirectional_attention": "vision",
            "layer_types": layer_types,
            "rms_norm_eps": 1e-6,
            "final_logit_softcapping": 30.0,
        },
        "vision_config": {
            "patch_size": 16,
            "hidden_size": 768,
            "mm_posemb_size": 64,
            "rms_norm_eps": 1e-6,
        },
        "audio_config": {
            "frame_size": 640,
            "rms_norm_eps": 1e-6,
        },
    }


class Gemma4UnifiedConfigTest(unittest.TestCase):
    def test_12b_unified_architecture_parameters(self):
        cfg = _sample_12b_unified_config()
        self.assertEqual(cfg["model_type"], "gemma4_unified")
        text = cfg["text_config"]
        self.assertEqual(text["num_hidden_layers"], 48)
        self.assertEqual(text["hidden_size"], 3840)
        self.assertEqual(text["num_attention_heads"], 16)
        self.assertEqual(text["num_key_value_heads"], 8)
        self.assertEqual(text["sliding_window"], 1024)
        self.assertEqual(text["max_position_embeddings"], 262144)
        self.assertEqual(text["layer_types"].count("sliding_attention"), 40)
        self.assertEqual(text["layer_types"].count("full_attention"), 8)
        self.assertTrue(text["attention_k_eq_v"])
        self.assertEqual(text["use_bidirectional_attention"], "vision")

    def test_processor_module_is_isolated_from_gemma4(self):
        mod = _load_processor_with_stub()
        self.assertTrue(callable(mod.pack_gemma4_unified_inputs))

    def test_checkpoint_config_when_available(self):
        checkpoint = os.environ.get("GEMMA4_UNIFIED_CHECKPOINT")
        if not checkpoint:
            self.skipTest("GEMMA4_UNIFIED_CHECKPOINT is not set")
        cfg = json.loads((Path(checkpoint) / "config.json").read_text())
        self.assertEqual(cfg["model_type"], "gemma4_unified")
        text = cfg["text_config"]
        self.assertEqual(text["num_hidden_layers"], 48)
        self.assertEqual(text["hidden_size"], 3840)
        self.assertEqual(text["num_attention_heads"], 16)
        self.assertEqual(text["num_key_value_heads"], 8)
        self.assertEqual(text["sliding_window"], 1024)
        self.assertEqual(text["max_position_embeddings"], 262144)


class _FakeAutoConfig:
    calls = []

    @classmethod
    def from_pretrained(cls, path, **kwargs):
        cls.calls.append(path)
        model_type = json.loads((Path(path) / "config.json").read_text())["model_type"]
        return types.SimpleNamespace(model_type=model_type)


class _FakeTokenizer:
    bos_token = "<bos>"


class _FakeAutoTokenizer:
    @classmethod
    def from_pretrained(cls, path, **kwargs):
        return _FakeTokenizer()


class _FakeAutoProcessor:
    fail = False

    @classmethod
    def from_pretrained(cls, path, **kwargs):
        if cls.fail:
            raise OSError("no processor files")
        return types.SimpleNamespace(
            tokenizer=_FakeTokenizer(),
            feature_extractor=types.SimpleNamespace(sampling_rate=16000),
        )


class Gemma4UnifiedProcessorRegistryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = _load_processor_with_stub()

    def setUp(self):
        _FakeAutoConfig.calls = []
        _FakeAutoProcessor.fail = False
        fake_transformers = types.ModuleType("transformers")
        fake_transformers.AutoConfig = _FakeAutoConfig
        fake_transformers.AutoProcessor = _FakeAutoProcessor
        fake_transformers.AutoTokenizer = _FakeAutoTokenizer
        modules = dict(_stub_modules())
        modules.update(
            {
                f"infinilm.processors.{k}": v
                for k, v in _LOADED_PROCESSOR_MODULES.items()
            }
        )
        modules["transformers"] = fake_transformers
        patcher = mock.patch.dict(sys.modules, modules)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.registry = _LOADED_PROCESSOR_MODULES["processor"]
        self.basic = _LOADED_PROCESSOR_MODULES["basic_llm_processor"]

    def _auto_processor_factory(self):
        path = REPO_ROOT / "python/infinilm/processors/__init__.py"
        spec = importlib.util.spec_from_file_location(
            "infinilm.processors", path, submodule_search_locations=[str(path.parent)]
        )
        package = importlib.util.module_from_spec(spec)
        sys.modules["infinilm.processors"] = package
        spec.loader.exec_module(package)
        return package.AutoInfinilmProcessor

    def _checkpoint(self, model_type):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        config = {"model_type": model_type, "image_token_id": 7, "audio_token_id": 8}
        (Path(directory.name) / "config.json").write_text(json.dumps(config))
        return directory.name, config

    def test_registry_resolves_gemma4_unified_only(self):
        cls = self.registry.get_processor_class("gemma4_unified")
        self.assertIs(cls, self.module.Gemma4UnifiedProcessor)
        self.assertTrue(issubclass(cls, self.basic.BasicLLMProcessor))
        self.assertEqual(
            self.registry._BUILTIN_PROCESSORS["gemma4_unified"],
            ("gemma4_unified_processor", "Gemma4UnifiedProcessor"),
        )
        # Plain Gemma 4 and other families keep their own processors.
        self.assertNotIn("gemma4", self.registry._BUILTIN_PROCESSORS)
        self.assertIs(
            self.registry.get_processor_class("gemma4"), self.basic.BasicLLMProcessor
        )
        self.assertEqual(
            self.registry._BUILTIN_PROCESSORS["qwen3_5"],
            ("qwen3_5_processor", "Qwen35Processor"),
        )
        self.assertEqual(
            self.registry._BUILTIN_PROCESSORS["default"],
            ("basic_llm_processor", "BasicLLMProcessor"),
        )

    def test_auto_processor_reads_raw_model_type_without_autoconfig(self):
        factory = self._auto_processor_factory()
        path, config = self._checkpoint("gemma4_unified")
        processor = factory.from_pretrained(path)
        self.assertIsInstance(processor, self.module.Gemma4UnifiedProcessor)
        self.assertEqual(_FakeAutoConfig.calls, [])
        self.assertEqual(processor.config, config)
        self.assertIsNotNone(processor.processor)
        self.assertIs(processor.tokenizer, processor.processor.tokenizer)

    def test_auto_processor_keeps_gemma4_on_the_default_path(self):
        factory = self._auto_processor_factory()
        path, _ = self._checkpoint("gemma4")
        processor = factory.from_pretrained(path)
        self.assertEqual(_FakeAutoConfig.calls, [path])
        self.assertIs(type(processor), self.basic.BasicLLMProcessor)

    def test_text_only_fallback_when_media_processor_is_unavailable(self):
        _FakeAutoProcessor.fail = True
        path, _ = self._checkpoint("gemma4_unified")
        processor = self.module.Gemma4UnifiedProcessor(path)
        self.assertIsNone(processor.processor)
        self.assertIsInstance(processor.tokenizer, _FakeTokenizer)
        with self.assertRaisesRegex(RuntimeError, "no processor files"):
            processor("<bos>p", images=["img"])


if __name__ == "__main__":
    unittest.main()
