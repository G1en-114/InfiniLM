"""Adapt local Transformers Gemma 4 Unified processor output to InfiniLM."""

import json
import os

from .. import _core
from ..llm.scheduler import SchedulerOutput
from ..llm.static_scheduler import StaticSchedulerOutput
from ..multimodal.multimodal import resample_audio
from .basic_llm_processor import BasicLLMProcessor

# Keys from pack_gemma4_unified_inputs consumed by the prefill forward only.
_GEMMA4_UNIFIED_MEDIA_KEYS = (
    "visual_token_ranges",
    "pixel_values",
    "vision_position_indices",
    "audio_token_ranges",
    "audio_values",
)


def _ranges(tokens, token_id, lengths):
    positions = (tokens == token_id).nonzero(as_tuple=True)[0].tolist()
    if len(positions) != sum(lengths):
        raise ValueError("Gemma 4 Unified media frames must match prompt placeholders")
    ranges = []
    offset = 0
    for length in lengths:
        if length <= 0:
            raise ValueError("Gemma 4 Unified media must contain valid frames")
        start = positions[offset]
        end = positions[offset + length - 1] + 1
        if end - start != length:
            raise ValueError("Gemma 4 Unified media placeholders must be contiguous")
        ranges.extend((start, end))
        offset += length
    return ranges


def pack_gemma4_unified_inputs(processed, config):
    """Return keyword arguments for InferEngine.generate from one unpadded prompt.

    Use the checkpoint's Transformers processor with return_tensors="pt".
    Media preprocessing stays on the host. InfiniLM performs the learned
    projections and attention on the engine device.
    """
    tokens = processed["input_ids"]
    if tokens.ndim != 2 or tokens.shape[0] != 1 or tokens.shape[1] == 0:
        raise ValueError("Gemma 4 Unified expects one nonempty prompt")
    if "attention_mask" in processed and not processed["attention_mask"].all():
        raise ValueError("Gemma 4 Unified expects an unpadded prompt")
    if "pixel_values_videos" in processed:
        raise ValueError("Gemma 4 Unified accepts images and audio")

    tokens = tokens.cpu()
    ids = tokens[0]
    result = {"input_ids": _core.from_torch(tokens)}
    if "pixel_values" in processed:
        pixels = processed["pixel_values"].cpu()
        positions = processed["image_position_ids"].cpu()
        if pixels.ndim != 3 or positions.shape != (*pixels.shape[:2], 2):
            raise ValueError("Gemma 4 Unified image patches and coordinates disagree")
        limit = config["vision_config"]["mm_posemb_size"]
        patches, indices, lengths = [], [], []
        for image, coordinates in zip(pixels, positions):
            valid = (coordinates != -1).any(dim=-1)
            coordinates = coordinates[valid]
            if not ((coordinates >= 0) & (coordinates < limit)).all():
                raise ValueError(
                    "Gemma 4 Unified image coordinates exceed the positional table"
                )
            # Keep the reference projection's full matrix extent. Place valid
            # rows first so the projected prefix matches the image placeholders.
            order = (~valid).long().argsort(stable=True)
            patches.append(image[order])
            lengths.append(len(coordinates))
            flattened = 2 * coordinates
            flattened[:, 1] += 1
            indices.append(_core.from_torch(flattened))
        result["visual_token_ranges"] = _ranges(ids, config["image_token_id"], lengths)
        result["pixel_values"] = [_core.from_torch(image) for image in patches]
        result["vision_position_indices"] = indices
    elif "image_token_id" in config and (ids == config["image_token_id"]).any():
        raise ValueError(
            "Gemma 4 Unified prompt contains placeholders without image patches"
        )

    if "input_features" in processed:
        features = processed["input_features"].cpu()
        mask = processed["input_features_mask"].cpu().bool()
        if features.ndim != 3 or features.shape[:2] != mask.shape:
            raise ValueError("Gemma 4 Unified waveform frames and mask disagree")
        frames = [audio[valid] for audio, valid in zip(features, mask)]
        result["audio_token_ranges"] = _ranges(
            ids, config["audio_token_id"], [len(audio) for audio in frames]
        )
        result["audio_values"] = [_core.from_torch(audio) for audio in frames]
    elif "audio_token_id" in config and (ids == config["audio_token_id"]).any():
        raise ValueError(
            "Gemma 4 Unified prompt contains placeholders without audio frames"
        )
    return result


def _token_spans(prompt_token_ids, token_id):
    """Return ``[start, end)`` for each contiguous run of ``token_id``."""
    spans = []
    i = 0
    count = len(prompt_token_ids)
    while i < count:
        if int(prompt_token_ids[i]) != token_id:
            i += 1
            continue
        start = i
        while i < count and int(prompt_token_ids[i]) == token_id:
            i += 1
        spans.append((start, i))
    return spans


class Gemma4UnifiedProcessor(BasicLLMProcessor):
    """OpenAI chat requests to Gemma 4 Unified prompts with image and audio.

    Media are prepared on the host by the checkpoint's Transformers processor.
    Only the prefill forward receives media tensors; decode inputs are the
    plain static-cache inputs so the device decode graph remains eligible.
    """

    def __init__(self, model_dir_path: str):
        with open(os.path.join(model_dir_path, "config.json"), "r") as f:
            self.config = json.load(f)
        from transformers import AutoProcessor, AutoTokenizer

        try:
            self.processor = AutoProcessor.from_pretrained(
                model_dir_path, trust_remote_code=True
            )
            self.tokenizer = self.processor.tokenizer
            self._processor_error = None
        except Exception as exc:  # noqa: BLE001 - text-only fallback
            self.processor = None
            self._processor_error = exc
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_dir_path, trust_remote_code=True
            )

    def _require_media_processor(self):
        if self.processor is None:
            raise RuntimeError(
                "Gemma 4 Unified image/audio requests need the checkpoint's "
                "Transformers processor, which failed to load: "
                f"{self._processor_error!r}"
            )
        return self.processor

    @staticmethod
    def _normalize_content(content):
        if not isinstance(content, list):
            return content
        normalized = []
        for item in content:
            if isinstance(item, str):
                normalized.append({"type": "text", "text": item})
                continue
            item_type = item.get("type")
            if item_type == "text":
                normalized.append({"type": "text", "text": item.get("text", "")})
            elif item_type in ("image_url", "image"):
                normalized.append({"type": "image"})
            elif item_type in ("audio_url", "input_audio", "audio"):
                normalized.append({"type": "audio"})
            elif item_type in ("video_url", "video"):
                raise ValueError(
                    "Gemma 4 Unified accepts images and audio; video input is "
                    "not supported"
                )
            else:
                raise ValueError(
                    f"Unsupported Gemma 4 Unified content type: {item_type}"
                )
        return normalized

    def apply_chat_template(
        self,
        conversation,
        add_generation_prompt: bool = False,
        tokenize: bool = True,
        **kwargs,
    ):
        normalized_conversation = [
            {**message, "content": self._normalize_content(message.get("content"))}
            for message in conversation
        ]
        template_owner = (
            self.processor if self.processor is not None else self.tokenizer
        )
        return template_owner.apply_chat_template(
            conversation=normalized_conversation,
            add_generation_prompt=add_generation_prompt,
            tokenize=tokenize,
            **kwargs,
        )

    def __call__(
        self,
        prompt,
        images=None,
        videos=None,
        audios=None,
        return_tensors: str = None,
        audio_sampling_rates=None,
        **kwargs,
    ) -> dict:
        if videos:
            raise ValueError("Gemma 4 Unified accepts images and audio")
        if not images and not audios:
            # The rendered chat prompt already starts with <bos>.
            return super().__call__(prompt, return_tensors=return_tensors or "pt")

        processor = self._require_media_processor()
        media_kwargs = {}
        if images:
            media_kwargs["images"] = list(images)
        if audios:
            audio_proc = getattr(processor, "audio_processor", None) or getattr(
                processor, "feature_extractor", None
            )
            target_sr = int(getattr(audio_proc, "sampling_rate", None) or 16000)
            rates = list(audio_sampling_rates or [])
            if rates and len(rates) != len(audios):
                raise ValueError(
                    "Gemma 4 Unified needs one sampling rate per audio input"
                )
            rates += [None] * (len(audios) - len(rates))
            media_kwargs["audio"] = [
                resample_audio(audio, rate, target_sr)
                for audio, rate in zip(audios, rates)
            ]
            media_kwargs["sampling_rate"] = target_sr
        # Mirror Transformers' processor chat path: a rendered prompt that
        # already starts with <bos> must not receive a second one.
        bos_token = getattr(self.tokenizer, "bos_token", None)
        if bos_token and isinstance(prompt, str) and prompt.startswith(bos_token):
            kwargs.setdefault("add_special_tokens", False)
        return processor(
            text=prompt,
            return_tensors=return_tensors or "pt",
            **media_kwargs,
            **kwargs,
        )

    def get_mm_token_index_list(
        self, prompt_token_ids, image_ids=None, video_ids=None, audio_ids=None, **kwargs
    ):
        if video_ids:
            raise ValueError("Gemma 4 Unified accepts images and audio")
        mappings = []
        for name, key, ids in (
            ("image", "image_token_id", image_ids or []),
            ("audio", "audio_token_id", audio_ids or []),
        ):
            token_id = self.config.get(key)
            spans = [] if token_id is None else _token_spans(prompt_token_ids, token_id)
            if len(spans) != len(ids):
                raise ValueError(
                    f"Gemma 4 Unified found {len(spans)} {name} placeholder "
                    f"spans for {len(ids)} {name} inputs"
                )
            mappings.extend(
                {"start_index": start, "end_index": end - 1, "identifier": identifier}
                for (start, end), identifier in zip(spans, ids)
            )
        mappings.sort(key=lambda mapping: mapping["start_index"])
        return mappings

    def build_model_inputs(
        self,
        scheduler_output: SchedulerOutput | StaticSchedulerOutput,
        temperature: float = 1.0,
        top_p: float = 0.8,
        top_k: int = 1,
        **kwargs,
    ) -> dict:
        if not isinstance(scheduler_output, StaticSchedulerOutput):
            raise ValueError(
                "gemma4_unified requires the static KV cache; start the server "
                "without --enable-paged-attn"
            )
        model_inputs = self._build_model_input_from_static_scheduler_output(
            scheduler_output, temperature, top_p, top_k
        )
        if not scheduler_output.is_prefill:
            # Decode stays media-free so the device decode graph can replay.
            return model_inputs
        req = scheduler_output.scheduled_requests[0]
        if not req.has_multimodal_inputs or req.processed_inputs is None:
            return model_inputs
        if scheduler_output.prefix_hit_len != 0:
            raise ValueError(
                "Gemma 4 Unified media prompts cannot reuse a cached prefix"
            )
        packed = pack_gemma4_unified_inputs(req.processed_inputs, self.config)
        for key in _GEMMA4_UNIFIED_MEDIA_KEYS:
            if key in packed:
                model_inputs[key] = packed[key]
        return model_inputs
