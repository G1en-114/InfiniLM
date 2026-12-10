"""Offline unit tests for audio multimodal resolution and Gemma 4 Unified packing."""

import base64
import importlib.util
import sys
import tempfile
import types
import unittest
import wave
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_module(name: str, path: Path, stubs: dict | None = None):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    saved = {}
    try:
        for mod_name, mod_obj in (stubs or {}).items():
            saved[mod_name] = sys.modules.get(mod_name)
            sys.modules[mod_name] = mod_obj
        spec.loader.exec_module(module)
    finally:
        for mod_name, prev in saved.items():
            if prev is None:
                sys.modules.pop(mod_name, None)
            else:
                sys.modules[mod_name] = prev
    return module


def _make_wav_bytes(samples: np.ndarray, rate: int = 16000, channels: int = 1) -> bytes:
    pcm = np.clip(np.round(samples * 32767.0), -32768, 32767).astype("<i2")
    if channels > 1:
        pcm = np.repeat(pcm[:, None], channels, axis=1)
    buf = BytesIO()
    with wave.open(buf, "wb") as writer:
        writer.setnchannels(channels)
        writer.setsampwidth(2)
        writer.setframerate(rate)
        writer.writeframes(pcm.tobytes())
    return buf.getvalue()


def _make_png_data_url() -> str:
    img = Image.fromarray(np.full((8, 8, 3), 120, dtype=np.uint8))
    buf = BytesIO()
    img.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


_multimodal = _load_module(
    "infinilm_multimodal_test_target",
    REPO_ROOT / "python/infinilm/multimodal/multimodal.py",
)

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


class _StubSchedulerOutput:
    """Stand-in for the paged scheduler output used by isolation tests."""


class _StubStaticSchedulerOutput:
    """Minimal static scheduler output with the attributes processors read."""

    def __init__(self, requests, *, is_prefill, prefix_hit_len=0, row_length=4096):
        self.scheduled_requests = list(requests)
        self.num_requests = len(self.scheduled_requests)
        self.is_prefill = is_prefill
        self.prefix_hit_len = prefix_hit_len
        self.physical_row = 0
        self.physical_rows = [0]
        self.cache_capacity = 1
        self.cache_row_length = row_length


def _core_from_list(data, dtype=None):
    return torch.tensor(data, dtype=dtype)


_STUB_MODULES = None


def _stub_modules():
    """Return singleton stubs so classes keep their identity across loads."""
    global _STUB_MODULES
    if _STUB_MODULES is not None:
        return _STUB_MODULES
    pkg = types.ModuleType("infinilm")
    pkg.__path__ = [str(REPO_ROOT / "python/infinilm")]
    proc_pkg = types.ModuleType("infinilm.processors")
    proc_pkg.__path__ = [str(REPO_ROOT / "python/infinilm/processors")]
    mm_pkg = types.ModuleType("infinilm.multimodal")
    mm_pkg.__path__ = [str(REPO_ROOT / "python/infinilm/multimodal")]
    llm_pkg = types.ModuleType("infinilm.llm")
    llm_pkg.__path__ = []
    scheduler = types.ModuleType("infinilm.llm.scheduler")
    scheduler.SchedulerOutput = _StubSchedulerOutput
    static_scheduler = types.ModuleType("infinilm.llm.static_scheduler")
    static_scheduler.StaticSchedulerOutput = _StubStaticSchedulerOutput
    core_stub = types.SimpleNamespace(
        from_torch=lambda tensor: tensor.clone(),
        from_list=_core_from_list,
        int32=getattr(torch, "int32", None),
        int64=getattr(torch, "int64", None),
    )
    pkg._core = core_stub
    _STUB_MODULES = {
        "infinilm": pkg,
        "infinilm._core": core_stub,
        "infinilm.processors": proc_pkg,
        "infinilm.multimodal": mm_pkg,
        "infinilm.multimodal.multimodal": _multimodal,
        "infinilm.llm": llm_pkg,
        "infinilm.llm.scheduler": scheduler,
        "infinilm.llm.static_scheduler": static_scheduler,
    }
    return _STUB_MODULES


_LOADED_PROCESSOR_MODULES = {}


def _load_processor_module(module_name: str, extra_stubs: dict | None = None):
    """Load ``infinilm.processors.<module_name>`` from source under stubs."""
    key = module_name
    if key in _LOADED_PROCESSOR_MODULES and not extra_stubs:
        return _LOADED_PROCESSOR_MODULES[key]
    stubs = dict(_stub_modules())
    # Share already-loaded processor modules so isinstance checks agree.
    for name, module in _LOADED_PROCESSOR_MODULES.items():
        stubs[f"infinilm.processors.{name}"] = module
    stubs.update(extra_stubs or {})
    module = _load_module(
        f"infinilm.processors.{module_name}",
        REPO_ROOT / f"python/infinilm/processors/{module_name}.py",
        stubs=stubs,
    )
    if not extra_stubs:
        _LOADED_PROCESSOR_MODULES[key] = module
    return module


def _load_processor_with_stub():
    for dependency in ("processor", "basic_llm_processor"):
        _load_processor_module(dependency)
    return _load_processor_module("gemma4_unified_processor")


class MultimodalAudioResolutionTest(unittest.TestCase):
    def test_has_multimodal_inputs_detects_audio_types(self):
        self.assertFalse(
            _multimodal.has_multimodal_inputs(
                [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]
            )
        )
        self.assertTrue(
            _multimodal.has_multimodal_inputs(
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "audio_url", "audio_url": {"url": "a.wav"}}
                        ],
                    }
                ]
            )
        )
        self.assertTrue(
            _multimodal.has_multimodal_inputs(
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_audio", "input_audio": {"data": ""}}
                        ],
                    }
                ]
            )
        )

    def test_resolve_audio_file_data_url_input_audio_and_predecoded(self):
        wave_in = 0.25 * np.sin(np.linspace(0.0, 2.0 * np.pi, 64, dtype=np.float32))
        wav_bytes = _make_wav_bytes(wave_in, channels=2)
        encoded = base64.b64encode(wav_bytes).decode("ascii")
        data_url = f"data:audio/wav;base64,{encoded}"

        with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
            tmp.write(wav_bytes)
            tmp.flush()
            messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": _make_png_data_url()},
                        },
                        {"type": "audio_url", "audio_url": {"url": tmp.name}},
                        {"type": "audio_url", "audio_url": {"url": data_url}},
                        {
                            "type": "input_audio",
                            "input_audio": {"data": encoded, "format": "wav"},
                        },
                        {"type": "audio_url", "audio_url": {"url": wave_in}},
                        {"type": "text", "text": "describe"},
                    ],
                }
            ]
            resolved = _multimodal.resolve_multimodal_inputs(messages)

        self.assertEqual(len(resolved["images"]), 1)
        self.assertEqual(len(resolved["audios"]), 4)
        self.assertEqual(resolved["audio_urls"][0], tmp.name)
        self.assertTrue(resolved["audio_urls"][1].startswith("data:audio:"))
        self.assertEqual(resolved["audio_urls"][1], resolved["audio_urls"][2])
        self.assertEqual(resolved["audio_urls"][3], "predecoded_audio:3:64")
        self.assertEqual(resolved["audio_sampling_rates"], [16000, 16000, 16000, None])
        for waveform in resolved["audios"]:
            self.assertEqual(waveform.dtype, np.float32)
            self.assertEqual(waveform.shape, (64,))
            np.testing.assert_allclose(waveform, wave_in, atol=2e-4)

    def test_reject_invalid_audio_base64(self):
        with self.assertRaises(ValueError):
            _multimodal.resolve_multimodal_inputs(
                [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "audio_url",
                                "audio_url": {
                                    "url": "data:audio/wav;base64,!!!notbase64!!!"
                                },
                            }
                        ],
                    }
                ]
            )


@unittest.skipUnless(torch is not None, "torch is required for processor packing tests")
class Gemma4UnifiedProcessorPackingTest(unittest.TestCase):
    CONFIG = {
        "image_token_id": 100,
        "audio_token_id": 200,
        "vision_config": {"mm_posemb_size": 16},
    }

    @classmethod
    def setUpClass(cls):
        cls.processor = _load_processor_with_stub()

    def test_pack_multi_image_and_audio_mixed_prompt(self):
        # Prompt: [1, img1(2), 2, aud1(3), 3, img2(1), 4]
        input_ids = torch.tensor([[1, 100, 100, 2, 200, 200, 200, 3, 100, 4]])
        # Two images padded to 4 rows each; valid patches interleaved with padding (-1, -1).
        pixels = torch.arange(2 * 4 * 6, dtype=torch.float32).reshape(2, 4, 6)
        coords = torch.tensor(
            [
                [[-1, -1], [2, 3], [-1, -1], [4, 5]],
                [[1, 0], [-1, -1], [-1, -1], [-1, -1]],
            ],
            dtype=torch.long,
        )
        audio = torch.arange(1 * 5 * 8, dtype=torch.float32).reshape(1, 5, 8)
        audio_mask = torch.tensor([[1, 0, 1, 1, 0]], dtype=torch.long)

        packed = self.processor.pack_gemma4_unified_inputs(
            {
                "input_ids": input_ids,
                "attention_mask": torch.ones_like(input_ids),
                "pixel_values": pixels,
                "image_position_ids": coords,
                "input_features": audio,
                "input_features_mask": audio_mask,
            },
            self.CONFIG,
        )

        self.assertEqual(packed["visual_token_ranges"], [1, 3, 8, 9])
        self.assertEqual(packed["audio_token_ranges"], [4, 7])
        self.assertEqual(len(packed["pixel_values"]), 2)
        # Padded row extent (4 rows) is preserved, with valid rows moved to the prefix.
        self.assertEqual(tuple(packed["pixel_values"][0].shape), (4, 6))
        self.assertTrue(torch.equal(packed["pixel_values"][0][0], pixels[0][1]))
        self.assertTrue(torch.equal(packed["pixel_values"][0][1], pixels[0][3]))
        self.assertTrue(
            torch.equal(
                packed["vision_position_indices"][0],
                torch.tensor([[4, 7], [8, 11]], dtype=torch.long),
            )
        )
        self.assertTrue(
            torch.equal(
                packed["vision_position_indices"][1],
                torch.tensor([[2, 1]], dtype=torch.long),
            )
        )
        self.assertEqual(len(packed["audio_values"]), 1)
        self.assertEqual(tuple(packed["audio_values"][0].shape), (3, 8))
        self.assertTrue(torch.equal(packed["audio_values"][0][0], audio[0][0]))
        self.assertTrue(torch.equal(packed["audio_values"][0][1], audio[0][2]))
        self.assertTrue(torch.equal(packed["audio_values"][0][2], audio[0][3]))

    def test_reject_non_contiguous_placeholders_and_video(self):
        with self.assertRaisesRegex(ValueError, "contiguous"):
            self.processor.pack_gemma4_unified_inputs(
                {
                    "input_ids": torch.tensor([[1, 100, 2, 100, 3]]),
                    "pixel_values": torch.zeros((1, 2, 6)),
                    "image_position_ids": torch.tensor([[[0, 0], [0, 1]]]),
                },
                self.CONFIG,
            )
        with self.assertRaisesRegex(ValueError, "images and audio"):
            self.processor.pack_gemma4_unified_inputs(
                {
                    "input_ids": torch.tensor([[1, 2]]),
                    "pixel_values_videos": torch.zeros((1, 2, 6)),
                },
                self.CONFIG,
            )
        with self.assertRaisesRegex(ValueError, "positional table"):
            self.processor.pack_gemma4_unified_inputs(
                {
                    "input_ids": torch.tensor([[1, 100, 2]]),
                    "pixel_values": torch.zeros((1, 1, 6)),
                    "image_position_ids": torch.tensor([[[16, 0]]]),
                },
                self.CONFIG,
            )


def _tone(rate: int, seconds: float, freq: float = 440.0, amp: float = 0.25):
    t = np.arange(int(round(rate * seconds)), dtype=np.float64) / rate
    return (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def _dominant_hz(waveform: np.ndarray, rate: int) -> float:
    spectrum = np.abs(np.fft.rfft(waveform * np.hanning(len(waveform))))
    return float(np.argmax(spectrum) * rate / len(waveform))


def _encode_mp3_with_ffmpeg(samples: np.ndarray, rate: int, channels: int):
    """Encode float PCM to MP3 bytes in memory, or return None without ffmpeg."""
    import shutil
    import subprocess

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return None
    pcm = np.repeat(samples[:, None], channels, axis=1).astype("<f4")
    result = subprocess.run(
        [
            ffmpeg,
            "-nostdin",
            "-v",
            "error",
            "-f",
            "f32le",
            "-ar",
            str(rate),
            "-ac",
            str(channels),
            "-i",
            "pipe:0",
            "-f",
            "mp3",
            "-b:a",
            "128k",
            "pipe:1",
        ],
        input=pcm.tobytes(),
        capture_output=True,
    )
    if result.returncode != 0 or not result.stdout:
        return None
    return result.stdout


class AudioSampleRateTest(unittest.TestCase):
    def test_24khz_wav_reports_rate_and_resamples_to_16khz(self):
        source = _tone(24000, 1.5)
        wav_bytes = _make_wav_bytes(source, rate=24000)
        with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
            tmp.write(wav_bytes)
            tmp.flush()
            resolved = _multimodal.resolve_multimodal_inputs(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "transcribe"},
                        {"type": "audio_url", "audio_url": {"url": tmp.name}},
                    ],
                }
            )
        self.assertEqual(resolved["audio_sampling_rates"], [24000])
        waveform = resolved["audios"][0]
        self.assertEqual(waveform.shape, (36000,))
        resampled = _multimodal.resample_audio(waveform, 24000, 16000)
        self.assertEqual(resampled.dtype, np.float32)
        self.assertEqual(resampled.shape[0], 36000 * 16000 // 24000)
        self.assertAlmostEqual(resampled.shape[0] / waveform.shape[0], 16000 / 24000)
        self.assertAlmostEqual(_dominant_hz(resampled, 16000), 440.0, delta=2.0)

    def test_stereo_44k1_resamples_to_16khz_with_exact_ratio(self):
        source = _tone(44100, 2.0)
        resampled = _multimodal.resample_audio(source, 44100, 16000)
        self.assertEqual(resampled.shape[0], 32000)
        self.assertAlmostEqual(resampled.shape[0] / source.shape[0], 16000 / 44100)
        self.assertAlmostEqual(_dominant_hz(resampled, 16000), 440.0, delta=2.0)

    def test_resample_passthrough_is_zero_copy(self):
        source = _tone(16000, 0.1)
        self.assertIs(_multimodal.resample_audio(source, None, 16000), source)
        self.assertIs(_multimodal.resample_audio(source, 16000, 16000), source)

    def test_resample_numpy_fallback_without_scipy_or_torchaudio(self):
        from unittest import mock

        source = _tone(24000, 0.5)
        blocked = {
            "scipy": None,
            "scipy.signal": None,
            "torchaudio": None,
            "torchaudio.functional": None,
        }
        with mock.patch.dict(sys.modules, blocked):
            resampled = _multimodal.resample_audio(source, 24000, 16000)
        self.assertEqual(resampled.shape[0], 8000)
        self.assertAlmostEqual(_dominant_hz(resampled, 16000), 440.0, delta=4.0)

    def test_decoder_chain_falls_back_and_downmixes_stereo(self):
        from unittest import mock

        calls = []

        def failing(_data):
            calls.append("failing")
            raise RuntimeError("codec missing")

        def stereo(_data):
            calls.append("stereo")
            left = np.full(10, 0.5, dtype=np.float32)
            right = np.full(10, -0.25, dtype=np.float32)
            return _multimodal._to_mono(np.stack([left, right], axis=1), 1), 44100

        decoders = (("first", failing), ("second", stereo))
        with mock.patch.object(_multimodal, "_AUDIO_DECODERS", decoders):
            waveform, rate = _multimodal._decode_audio_bytes(b"ID3 not a wav")
        self.assertEqual(calls, ["failing", "stereo"])
        self.assertEqual(rate, 44100)
        np.testing.assert_allclose(waveform, np.full(10, 0.125, dtype=np.float32))

        with mock.patch.object(_multimodal, "_AUDIO_DECODERS", decoders[:1]):
            with self.assertRaisesRegex(ValueError, "no decoder succeeded"):
                _multimodal._decode_audio_bytes(b"ID3 not a wav")

    def test_real_mp3_44k1_stereo_when_encoder_available(self):
        source = _tone(44100, 1.0)
        mp3_bytes = _encode_mp3_with_ffmpeg(source, 44100, channels=2)
        if mp3_bytes is None:
            self.skipTest("ffmpeg with an MP3 encoder is not available")
        encoded = base64.b64encode(mp3_bytes).decode("ascii")
        resolved = _multimodal.resolve_multimodal_inputs(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "transcribe"},
                    {
                        "type": "audio_url",
                        "audio_url": {"url": f"data:audio/mpeg;base64,{encoded}"},
                    },
                ],
            }
        )
        self.assertEqual(resolved["audio_sampling_rates"], [44100])
        waveform = resolved["audios"][0]
        self.assertEqual(waveform.ndim, 1)
        self.assertEqual(waveform.dtype, np.float32)
        # MP3 adds encoder delay/padding of at most a few frames.
        self.assertLess(abs(waveform.shape[0] - source.shape[0]), 4 * 1152)
        resampled = _multimodal.resample_audio(waveform, 44100, 16000)
        self.assertEqual(
            resampled.shape[0], int(round(waveform.shape[0] * 16000 / 44100))
        )
        self.assertAlmostEqual(_dominant_hz(resampled, 16000), 440.0, delta=3.0)

    def test_official_eval_package_audio_when_available(self):
        import os
        import zipfile

        package = os.environ.get("GEMMA4_EVAL_PACKAGE")
        if not package or not Path(package).is_file():
            self.skipTest("GEMMA4_EVAL_PACKAGE does not point to the eval zip")
        expected = {
            "assets/audio/bajie.wav": 24000,
            "assets/audio/Trump_WEF_2018_10s.mp3": 44100,
        }
        with zipfile.ZipFile(package) as archive:
            names = {Path(name).as_posix(): name for name in archive.namelist()}
            for suffix, rate in expected.items():
                member = next(v for k, v in names.items() if k.endswith(suffix))
                waveform, decoded_rate = _multimodal._decode_audio_bytes(
                    archive.read(member)
                )
                self.assertEqual(decoded_rate, rate)
                self.assertEqual(waveform.ndim, 1)
                resampled = _multimodal.resample_audio(waveform, rate, 16000)
                self.assertEqual(
                    resampled.shape[0], int(round(waveform.shape[0] * 16000 / rate))
                )


class _FakeTokenizer:
    bos_token = "<bos>"

    def __init__(self):
        self.calls = []

    def __call__(self, prompt, **kwargs):
        self.calls.append((prompt, kwargs))
        return {"input_ids": torch.tensor([[2, 10, 11]])}

    def apply_chat_template(self, conversation, **kwargs):
        self.calls.append(("template", conversation, kwargs))
        return "<bos>rendered-by-tokenizer"


class _FakeHFProcessor:
    def __init__(self, sampling_rate=16000):
        self.tokenizer = _FakeTokenizer()
        self.feature_extractor = types.SimpleNamespace(sampling_rate=sampling_rate)
        self.calls = []
        self.templates = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return {"input_ids": torch.tensor([[2, 100, 100, 3]])}

    def apply_chat_template(self, conversation, **kwargs):
        self.templates.append((conversation, kwargs))
        return "<bos>rendered"


@unittest.skipUnless(torch is not None, "torch is required for processor tests")
class Gemma4UnifiedProcessorClassTest(unittest.TestCase):
    CONFIG = {
        "model_type": "gemma4_unified",
        "image_token_id": 100,
        "audio_token_id": 200,
        "vision_config": {"mm_posemb_size": 16},
    }

    @classmethod
    def setUpClass(cls):
        cls.module = _load_processor_with_stub()

    def setUp(self):
        from unittest import mock

        # BasicLLMProcessor imports infinilm._core lazily at call time.
        patcher = mock.patch.dict(sys.modules, _stub_modules())
        patcher.start()
        self.addCleanup(patcher.stop)

    def _make(self, processor="fake"):
        instance = object.__new__(self.module.Gemma4UnifiedProcessor)
        instance.config = dict(self.CONFIG)
        instance.processor = _FakeHFProcessor() if processor == "fake" else processor
        instance.tokenizer = (
            instance.processor.tokenizer
            if instance.processor is not None
            else _FakeTokenizer()
        )
        instance._processor_error = None if processor == "fake" else "missing"
        return instance

    # -- apply_chat_template ------------------------------------------------
    def test_chat_template_keeps_official_eval_order(self):
        proc = self._make()
        conversation = [
            {"role": "system", "content": "be brief"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe this image."},
                    {"type": "image_url", "image_url": {"url": "/abs/pikachu.jpg"}},
                ],
            },
            {"role": "assistant", "content": "ok"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is said?"},
                    {"type": "audio_url", "audio_url": {"url": "/abs/bajie.wav"}},
                    {"type": "input_audio", "input_audio": {"data": "AAAA"}},
                    {"type": "text", "text": "Answer in Chinese."},
                ],
            },
        ]
        rendered = proc.apply_chat_template(
            conversation, add_generation_prompt=True, tokenize=False
        )
        self.assertEqual(rendered, "<bos>rendered")
        normalized, kwargs = proc.processor.templates[0]
        self.assertEqual(kwargs, {"add_generation_prompt": True, "tokenize": False})
        self.assertEqual(normalized[0], {"role": "system", "content": "be brief"})
        self.assertEqual(normalized[2], {"role": "assistant", "content": "ok"})
        self.assertEqual(
            normalized[1]["content"],
            [{"type": "text", "text": "Describe this image."}, {"type": "image"}],
        )
        self.assertEqual(
            normalized[3]["content"],
            [
                {"type": "text", "text": "What is said?"},
                {"type": "audio"},
                {"type": "audio"},
                {"type": "text", "text": "Answer in Chinese."},
            ],
        )
        # The caller's messages are not mutated.
        self.assertEqual(conversation[1]["content"][1]["type"], "image_url")

    def test_chat_template_rejects_video_and_falls_back_to_tokenizer(self):
        proc = self._make()
        with self.assertRaisesRegex(ValueError, "video"):
            proc.apply_chat_template(
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "video_url", "video_url": {"url": "a.mp4"}}
                        ],
                    }
                ]
            )
        text_only = self._make(processor=None)
        self.assertEqual(
            text_only.apply_chat_template(
                [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
                tokenize=False,
            ),
            "<bos>rendered-by-tokenizer",
        )

    # -- __call__ -------------------------------------------------------------
    def test_text_only_call_uses_tokenizer_without_extra_bos(self):
        proc = self._make()
        out = proc("<bos>hello")
        self.assertEqual(out["input_ids"].tolist(), [[2, 10, 11]])
        prompt, kwargs = proc.tokenizer.calls[-1]
        self.assertEqual(prompt, "<bos>hello")
        self.assertEqual(kwargs, {"return_tensors": "pt", "add_special_tokens": False})
        self.assertEqual(proc.processor.calls, [])

    def test_audio_call_resamples_each_audio_to_feature_extractor_rate(self):
        proc = self._make()
        wav_24k = _tone(24000, 0.3)
        mp3_44k = _tone(44100, 0.2)
        native_16k = _tone(16000, 0.1)
        proc(
            "<bos>prompt",
            images=["img"],
            audios=[wav_24k, mp3_44k, native_16k],
            audio_sampling_rates=[24000, 44100, None],
            return_tensors="pt",
        )
        call = proc.processor.calls[-1]
        self.assertEqual(call["text"], "<bos>prompt")
        self.assertEqual(call["images"], ["img"])
        self.assertEqual(call["sampling_rate"], 16000)
        self.assertEqual(call["return_tensors"], "pt")
        self.assertFalse(call["add_special_tokens"])
        self.assertEqual([len(a) for a in call["audio"]], [4800, 3200, 1600])
        self.assertIs(call["audio"][2], native_16k)
        for audio in call["audio"]:
            self.assertEqual(audio.dtype, np.float32)

    def test_single_audio_without_rates_is_passed_through(self):
        proc = self._make()
        audio = _tone(16000, 0.1)
        proc("no bos prompt", audios=[audio])
        call = proc.processor.calls[-1]
        self.assertEqual(len(call["audio"]), 1)
        self.assertIs(call["audio"][0], audio)
        self.assertNotIn("add_special_tokens", call)
        self.assertNotIn("images", call)

    def test_call_rejects_video_mismatched_rates_and_missing_processor(self):
        proc = self._make()
        with self.assertRaisesRegex(ValueError, "images and audio"):
            proc("<bos>p", videos=["clip.mp4"])
        with self.assertRaisesRegex(ValueError, "one sampling rate"):
            proc("<bos>p", audios=[_tone(16000, 0.1)], audio_sampling_rates=[1, 2])
        text_only = self._make(processor=None)
        with self.assertRaisesRegex(RuntimeError, "Transformers processor"):
            text_only("<bos>p", images=["img"])

    # -- get_mm_token_index_list ---------------------------------------------
    def test_mm_index_list_for_images_audio_and_interleaving(self):
        proc = self._make()
        ids = [2, 7, 100, 100, 100, 8, 9, 100, 100, 8, 5, 200, 200, 6, 100, 8]
        mapping = proc.get_mm_token_index_list(
            ids, image_ids=["a.jpg", "b.png", "c.png"], audio_ids=["x.wav"]
        )
        self.assertEqual(
            mapping,
            [
                {"start_index": 2, "end_index": 4, "identifier": "a.jpg"},
                {"start_index": 7, "end_index": 8, "identifier": "b.png"},
                {"start_index": 11, "end_index": 12, "identifier": "x.wav"},
                {"start_index": 14, "end_index": 14, "identifier": "c.png"},
            ],
        )
        audio_only = proc.get_mm_token_index_list(
            [2, 200, 200, 200, 3, 200, 4], audio_ids=["a", "b"]
        )
        self.assertEqual(
            audio_only,
            [
                {"start_index": 1, "end_index": 3, "identifier": "a"},
                {"start_index": 5, "end_index": 5, "identifier": "b"},
            ],
        )
        self.assertEqual(proc.get_mm_token_index_list([2, 3, 4]), [])

    def test_mm_index_list_rejects_count_mismatch(self):
        proc = self._make()
        with self.assertRaisesRegex(ValueError, "image"):
            proc.get_mm_token_index_list([2, 100, 3], image_ids=["a", "b"])
        with self.assertRaisesRegex(ValueError, "audio"):
            proc.get_mm_token_index_list([2, 200, 3], audio_ids=[])

    # -- build_model_inputs ---------------------------------------------------
    @staticmethod
    def _request(tokens, processed=None, generated=None):
        generated = list(generated or [])
        return types.SimpleNamespace(
            prompt_token_ids=list(tokens),
            generated_token_ids=generated,
            get_input_tokens=lambda: list(tokens),
            get_total_length=lambda: len(tokens) + len(generated),
            has_multimodal_inputs=processed is not None,
            processed_inputs=processed,
        )

    def _static(self, request, **kwargs):
        stubs = _stub_modules()
        output_cls = stubs["infinilm.llm.static_scheduler"].StaticSchedulerOutput
        return output_cls([request], **kwargs)

    MEDIA_KEYS = (
        "visual_token_ranges",
        "pixel_values",
        "vision_position_indices",
        "audio_token_ranges",
        "audio_values",
    )

    def test_text_only_prefill_has_no_media_fields(self):
        proc = self._make()
        inputs = proc.build_model_inputs(
            self._static(self._request([2, 10, 11, 12]), is_prefill=True),
            temperature=0.0,
            top_p=1.0,
            top_k=1,
        )
        self.assertEqual(inputs["input_ids"].tolist(), [[2, 10, 11, 12]])
        self.assertEqual(inputs["position_ids"].tolist(), [[0, 1, 2, 3]])
        self.assertEqual(inputs["temperature"], 0.0)
        for key in self.MEDIA_KEYS:
            self.assertNotIn(key, inputs)

    def test_image_prefill_packs_media_and_decode_stays_graph_clean(self):
        proc = self._make()
        tokens = [2, 5, 100, 100, 6, 7]
        processed = {
            "input_ids": torch.tensor([tokens]),
            "attention_mask": torch.ones((1, len(tokens)), dtype=torch.long),
            "pixel_values": torch.arange(24, dtype=torch.float32).reshape(1, 4, 6),
            "image_position_ids": torch.tensor([[[0, 0], [0, 1], [-1, -1], [-1, -1]]]),
        }
        request = self._request(tokens, processed)
        prefill = proc.build_model_inputs(self._static(request, is_prefill=True))
        self.assertEqual(prefill["input_ids"].tolist(), [tokens])
        self.assertEqual(prefill["visual_token_ranges"], [2, 4])
        self.assertEqual(len(prefill["pixel_values"]), 1)
        self.assertEqual(tuple(prefill["pixel_values"][0].shape), (4, 6))
        self.assertEqual(
            prefill["vision_position_indices"][0].tolist(), [[0, 1], [0, 3]]
        )
        self.assertNotIn("audio_token_ranges", prefill)

        decode_request = self._request(tokens, processed, generated=[42])
        decode = proc.build_model_inputs(self._static(decode_request, is_prefill=False))
        self.assertEqual(decode["input_ids"].tolist(), [[42]])
        self.assertEqual(decode["position_ids"].tolist(), [[len(tokens)]])
        self.assertEqual(decode["past_kv_lengths"].tolist(), [len(tokens)])
        for key in self.MEDIA_KEYS:
            self.assertNotIn(key, decode)

    def test_audio_prefill_packs_valid_frames(self):
        proc = self._make()
        tokens = [2, 5, 200, 200, 200, 6]
        processed = {
            "input_ids": torch.tensor([tokens]),
            "input_features": torch.arange(4 * 8, dtype=torch.float32).reshape(1, 4, 8),
            "input_features_mask": torch.tensor([[True, True, True, False]]),
        }
        inputs = proc.build_model_inputs(
            self._static(self._request(tokens, processed), is_prefill=True)
        )
        self.assertEqual(inputs["audio_token_ranges"], [2, 5])
        self.assertEqual(tuple(inputs["audio_values"][0].shape), (3, 8))
        for key in ("visual_token_ranges", "pixel_values", "vision_position_indices"):
            self.assertNotIn(key, inputs)

    def test_media_prefill_rejects_prefix_reuse_and_paged_output(self):
        proc = self._make()
        tokens = [2, 200, 3]
        processed = {
            "input_ids": torch.tensor([tokens]),
            "input_features": torch.zeros((1, 1, 8)),
            "input_features_mask": torch.tensor([[True]]),
        }
        with self.assertRaisesRegex(ValueError, "cached prefix"):
            proc.build_model_inputs(
                self._static(
                    self._request(tokens, processed), is_prefill=True, prefix_hit_len=1
                )
            )
        paged = _stub_modules()["infinilm.llm.scheduler"].SchedulerOutput()
        with self.assertRaisesRegex(ValueError, "--enable-paged-attn"):
            proc.build_model_inputs(paged)


if __name__ == "__main__":
    unittest.main()
