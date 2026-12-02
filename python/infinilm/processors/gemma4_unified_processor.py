"""Adapt local Transformers Gemma 4 Unified processor output to InfiniLM."""

from .. import _core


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
    import torch

    dtype_name = config.get("dtype") or config.get("torch_dtype")
    if dtype_name not in {"bfloat16", "float16", "float32"}:
        raise ValueError("Gemma 4 Unified requires a floating-point model dtype")
    dtype = getattr(torch, dtype_name)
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
        patches, indices = [], []
        for image, coordinates in zip(pixels, positions):
            valid = (coordinates != -1).any(dim=-1)
            coordinates = coordinates[valid]
            if not ((coordinates >= 0) & (coordinates < limit)).all():
                raise ValueError(
                    "Gemma 4 Unified image coordinates exceed the positional table"
                )
            patches.append(image[valid])
            flattened = 2 * coordinates
            flattened[:, 1] += 1
            indices.append(_core.from_torch(flattened))
        result["visual_token_ranges"] = _ranges(
            ids, config["image_token_id"], [len(image) for image in patches]
        )
        result["pixel_values"] = [
            _core.from_torch(image.to(dtype)) for image in patches
        ]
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
        result["audio_values"] = [_core.from_torch(audio.to(dtype)) for audio in frames]
    elif "audio_token_id" in config and (ids == config["audio_token_id"]).any():
        raise ValueError(
            "Gemma 4 Unified prompt contains placeholders without audio frames"
        )
    return result
